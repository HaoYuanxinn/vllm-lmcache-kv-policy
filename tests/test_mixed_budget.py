import io
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmark import mixed
from ops.batch import read
from ops.stack import Stack, StackConfig
from profiling.protocol import GPU_BYTES, item
from profiling.study import check_service

CFG = Path("configs")
OPTION = "--max-num-batched-tokens"


def boundary_args(arm):
    argv = item(arm, 42, 4, rate=2, l1_gib=4)["argv"]
    return [*argv[1:], "--profile", "boundary"]


class MixedBudgetTests(unittest.TestCase):
    def test_explicit_budget_is_the_only_change_to_the_service(self):
        for arm in ("C", "T"):
            original = mixed.config(arm, GPU_BYTES, 4, False, CFG)
            self.assertIs(type(original), StackConfig)
            self.assertNotIn("max_num_batched_tokens", asdict(original))
            check_service(arm, asdict(original), CFG, GPU_BYTES, l1_gib=4)
            for budget in (256, 512, 1024, 2048):
                with self.subTest(arm=arm, budget=budget):
                    service = mixed.config(arm, GPU_BYTES, 4, False, CFG, batch_tokens=budget)
                    record = asdict(service)
                    self.assertEqual(record, dict(asdict(original), max_num_batched_tokens=budget))
                    self.assertEqual(
                        service.vllm("/model"),
                        original.vllm("/model", max_num_batched_tokens=budget),
                    )
                    check_service(arm, record, CFG, GPU_BYTES, l1_gib=4, batch_tokens=budget)
                    with self.assertRaises(ValueError):
                        check_service(arm, record, CFG, GPU_BYTES, l1_gib=4)
                    for changed in (
                        asdict(original),
                        dict(record, max_num_batched_tokens=2048 if budget == 512 else 512),
                        dict(record, max_num_batched_tokens=float(budget)),
                        dict(record, gpu_bytes=None),
                    ):
                        with self.assertRaises(ValueError):
                            check_service(
                                arm, changed, CFG, GPU_BYTES, l1_gib=4, batch_tokens=budget
                            )

    def test_reject_unsupported_budgets_before_launch(self):
        for value in (0, 768, 4096, True, 512.0, "2048"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                mixed.config("C", GPU_BYTES, 4, False, CFG, batch_tokens=value)
        for value in (256, 1024):
            with self.subTest(arm="E", value=value), self.assertRaises(ValueError):
                mixed.config("E", GPU_BYTES, 4, False, CFG, batch_tokens=value)
        argv = [*boundary_args("C"), "--batch-tokens", "768"]
        with (
            patch.object(sys, "argv", argv),
            patch.object(sys, "stderr", io.StringIO()),
            self.assertRaises(SystemExit) as err,
        ):
            mixed.main()
        self.assertEqual(err.exception.code, 2)

    def test_cli_records_the_actual_launch_and_preserves_default_summary(self):
        for arm, budget in (("C", None), ("T", 256), ("T", 512), ("C", 1024), ("C", 2048)):
            with self.subTest(arm=arm, budget=budget), TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "model.safetensors.index.json").touch()
                (root / "vllm.log").write_text("GPU KV cache size: 74,880 tokens\n")
                argv = [*boundary_args(arm), "--model", tmp, "--out", tmp]
                if budget is not None:
                    argv.extend(["--batch-tokens", str(budget)])
                # Use real Stack.start and serialization, without ports or GPU processes.
                with (
                    patch.object(sys, "argv", argv),
                    patch("ops.stack.validate_workdir"),
                    patch("ops.stack.check_port_free"),
                    patch("ops.stack.wait_service"),
                    patch.object(Stack, "_launch") as launch,
                    patch.object(mixed.Corpus, "from_dir"),
                    patch.object(mixed, "prepare", return_value=([], [])),
                    patch.object(mixed, "replay", return_value=([], {})),
                    patch.object(mixed, "join", return_value={}),
                ):
                    mixed.main()
                result = read(root / "result.json")
                stack = read(root / "stack.json")
                self.assertEqual(result["profile"], "boundary")
                [args] = [c.args[1] for c in launch.call_args_list if c.args[0] == "vllm"]
                self.assertEqual(stack["vllm"], args)
                self.assertEqual(args.count(OPTION), 1)
                self.assertEqual(args[args.index(OPTION) + 1], str(budget or 2048))
                if budget is None:
                    self.assertNotIn("max_num_batched_tokens", stack["cfg"])
                    self.assertNotIn("batch_tokens", result)
                else:
                    self.assertEqual(stack["cfg"]["max_num_batched_tokens"], budget)
                    self.assertEqual(result["batch_tokens"], budget)
