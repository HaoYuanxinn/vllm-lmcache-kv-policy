"""Sanity-check Torch, pinned memory, CUDA IPC and the actual connector, without a model."""

import gc
import json
import sys
from importlib.metadata import version


def inspect_child(source, result):
    import torch

    torch.cuda.set_device(0)
    x = source.get(timeout=30)
    total = int(x.sum().item())
    x[0] = 73
    torch.cuda.synchronize()
    del x
    gc.collect()
    result.put(total)


def main():
    import lmcache.lmcache_native as native
    import torch
    import torch.multiprocessing as mp
    from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector

    report = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "vllm": version("vllm"),
        "lmcache": version("lmcache"),
        "connector": LMCacheMPConnector.__module__,
        "native": native.__name__,
        "gpu": [],
    }
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA devices available")
    for device in range(torch.cuda.device_count()):
        with torch.cuda.device(device):
            y = torch.ones((256, 256), dtype=torch.bfloat16, device=f"cuda:{device}")
            z = y @ y
            if not torch.all(z == 256).item():
                raise RuntimeError("BF16 GEMM mismatch")
            report["gpu"].append(
                {
                    "device": device,
                    "model": torch.cuda.get_device_name(device),
                    "sm": torch.cuda.get_device_capability(device),
                    "bf16": torch.cuda.is_bf16_supported(),
                    "vram_mib": torch.cuda.get_device_properties(device).total_memory >> 20,
                }
            )
            del y, z
    pinned = torch.arange(1024, dtype=torch.int64, pin_memory=True)
    x = pinned.to("cuda:0", non_blocking=True)
    torch.cuda.synchronize(0)
    ctx = mp.get_context("spawn")
    source, result = ctx.Queue(), ctx.Queue()
    proc = ctx.Process(target=inspect_child, args=(source, result))
    proc.start()
    source.put(x)
    proc.join(timeout=60)
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
        raise TimeoutError("CUDA IPC worker timed out")
    if proc.exitcode or result.get(timeout=3) != int(pinned.sum()) or x[0].item() != 73:
        raise RuntimeError(f"CUDA IPC failed, exit={proc.exitcode}")
    source.close()
    source.join_thread()
    result.close()
    del x
    gc.collect()
    torch.cuda.ipc_collect()
    report.update(pinned=pinned.is_pinned(), ipc="child read and wrote GPU0 storage", gemm="passed")
    print("GPU_CHECK=" + json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
