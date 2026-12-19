"""Follow one exported request across configurations using only standard Python."""

import argparse
import json
from pathlib import Path

from ops.batch import digest, read
from policy.core import Features

MIB = 1 << 20
ACTIONS = {"full": "完整前缀", "memory": "只取连续 L1", "none": "放弃外部 KV"}


def add_observations(base, row):
    """Attach actual engine observations by sequence number, never nearest time."""
    plans = [p for j in row.get("jobs", []) for p in j["plans"] if "observation" in p]
    if not plans:
        return
    from profiling.evidence import read_jsonl
    from profiling.feedback import history, witness

    path = base / "mp.jsonl"
    if digest(path) != read(base / "complete.json")["hashes"]["mp.jsonl"]:
        raise ValueError("调度快照文件的摘要不一致")
    observations = history(read_jsonl(path))
    for p in plans:
        p["sensor"] = witness(p, observations.get(p["observation"]))


def find_request(folder, key, arms=()):
    """Accept exact client ID, synthetic query key, or unique document label."""
    if not key:
        raise ValueError("请输入完整请求 ID、工单键或唯一文档名")
    by_arm = {}
    for item in read(folder / "manifest.json")["groups"]:
        group = item["id"]
        if Path(group).name != group or group in {".", ".."}:
            raise ValueError("无效分组名")
        parts = group.split("-")
        matches_arm = len(parts) > 1 and parts[1].isdigit() and parts[0] in (arms or ())
        if arms and group not in arms and not matches_arm:
            continue
        base = folder / group
        file = base / "samples.jsonl"
        if digest(file) != read(base / "complete.json")["hashes"]["samples.jsonl"]:
            raise ValueError(f"{group} 的逐请求记录摘要不一致")
        with file.open(encoding="utf-8") as src:
            for line in src:
                if key not in line:
                    continue
                r = json.loads(line)
                if key not in (r["id"], r.get("key"), r.get("doc")):
                    continue
                if group in by_arm:
                    raise ValueError(f"{group} 内文档重复，改用请求 ID 或 qa-种子-序号")
                add_observations(base, r)
                by_arm[group] = r
    if not by_arm:
        raise ValueError(f"找不到 {key}。请在含 manifest.json 的导出批次内查询")
    return by_arm


def explain(group, r):
    if not r.get("ok") or len(r["output_ids"]) != r["output_n"]:
        raise ValueError(f"请求 {r['id']} 未完整结束")
    ttft = (r["first_ns"] - r["sent_ns"]) / 1e6
    if abs(r["ttft_ms"] - ttft) > 1e-6:
        raise ValueError("首 token 时刻不一致")
    label = f"{group}   {r['id']}   输入 {r['prompt_n']}   输出 {r['output_n']}"
    lines = [label, "  首 token %.2f ms" % ttft]
    if r["tpot_ms"] is not None:
        value = (r["last_ns"] - r["first_ns"]) / (r["output_n"] - 1) / 1e6
        if abs(value - r["tpot_ms"]) > 1e-6:
            raise ValueError("解码计时不一致")
        lines[-1] += f"    TPOT {value:.2f} ms"
    if r.get("late_ms") is not None:
        lines[-1] += f"    发送滞后 {r['late_ms']:.2f} ms"
    e = r.get("engine")
    if e:
        local = e["local_cache_hit"]
        mp = e["external_kv_transfer"]
        compute = e["local_compute"]
        if local + mp + compute != r["prompt_n"]:
            raise ValueError("引擎来源与输入不守恒")
        lines.append(
            f"  引擎账   APC {local} + 外部新增 {mp} + 本地计算 {compute} = {r['prompt_n']}"
        )
    elif r.get("cached") is not None:
        lines.append(f"  单次响应报告缓存 {r['cached']} token。引擎分项按并发窗口核对。")
    if "jobs" not in r:
        lines.append("  本组没有逐请求 MP 追踪。")
    elif not r["jobs"]:
        lines.append("  这条记录没有非空预取任务。")
    for j in r.get("jobs", []):
        lines.append(
            f"  MP 任务 {j['job']}    查询对象 {j['requested']}    查找到结果 {j['lookup_ms']:.2f} ms"
        )
        for i, p in enumerate(j["plans"], 1):
            act = ACTIONS.get(p["action"], p["action"])
            if "searched" in p:
                x = Features(*(p[k] for k in ("searched", "memory", "full", "disk")))
                lines.append(
                    f"    规划 {i}    L1 连续 {x.memory}  完整 {x.full}  额外 {x.extra}  需读 {x.disk}    {act} ({p['reason']})"
                )
            else:
                lines.append(f"    规划 {i}    {act} ({p['reason']})")
            if "sensor" in p:
                s = p["sensor"]
                if s["fresh"]:
                    state = "较空" if s["calm"] else "繁忙"
                    lines.append(
                        f"      快照 {s['sequence']}    运行 {s['running']}  等待 {s['waiting']}  "
                        f"距采集开始 {s['age_ms']:.2f} ms  判为{state}"
                    )
                else:
                    lines.append(f"      快照 {s['sequence']}    缺失、采集失败或已过期")
        lines.append(
            f"    返回 L1 {j['l1']} 块、L2 {j['l2']} 块    提交读 {j['submitted_bytes'] / MIB:.2f} MiB"
        )
    for t in r.get("transfers", []):
        lines.append(
            f"  {t['direction'].capitalize()}    对象覆盖 {t['tokens']} token    逻辑 {t['bytes'] / MIB:.2f} MiB    事件间隔 {t['ms']:.2f} ms"
        )
    return "\n".join(lines)


def describe(rows):
    lines = [explain(group, r) for group, r in rows.items()]
    if len(lines) > 1:
        prompts = {r["prompt_sha256"] for r in rows.values()}
        outputs = {tuple(r["output_ids"]) for r in rows.values()}
        if len(prompts) != 1 or len(outputs) != 1:
            raise ValueError("输入或输出 token 不同，不能直接比较")
        lines.append(
            f"已核对 {len(rows)} 组。输入哈希与全部 {len(next(iter(outputs)))} 个输出 token 相同。"
        )
    lines.append("计时可能相互覆盖。不同部署测得的单次差值还包含排队、批处理与缓存状态影响。")
    return "\n\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("key")
    parser.add_argument("--arms", nargs="+")
    args = parser.parse_args()
    try:
        print(describe(find_request(args.folder, args.key, args.arms)))
    except (OSError, ValueError, KeyError) as e:
        parser.error(str(e))
