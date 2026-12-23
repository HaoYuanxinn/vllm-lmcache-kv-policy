# vLLM + LMCache 多级 KV 缓存与长上下文推理

本仓库基于 vLLM 0.33.0 和 LMCache 0.5.9，记录 Qwen2.5-7B-Instruct 在 RTX 4090 上的推理扩展实验。文档从 `A B C` 换成 `C A B` 后，连续前缀很难再命中，CacheBlend 可以找回移位的 KV，只重算部分位置。单卡实验把混合精度 KV、非前缀复用和动态分块调度放进同一个推理流程。双卡实验比较两张卡各自混跑预填充与解码（DP）和两张卡分工（1P1D）。

## 代码结构

| 机制 | 实现与回放入口 | 结果 |
| --- | --- | --- |
| 混合精度 KV | [引擎配置](ops/stack.py) · [精度与 SSD 读回](benchmark/precision.py) | [precision.csv](results/summary/precision.csv) |
| 动态分块调度 | [JointScheduler](policy/scheduler.py) · [Mooncake 回放](benchmark/mooncake.py) | [scheduler.csv](results/summary/scheduler.csv) |
| 调度消融 | [步时记录](profiling/step_trace.py) · [模块拆分与自然结束](benchmark/scheduler_ablation.py) | [scheduler-ablation.csv](results/summary/scheduler-ablation.csv) |
| 文档换序 | [连接器](policy/blend_connector.py) · [移位检查](benchmark/blend_probe.py) · [单请求生成](benchmark/blend_e2e.py) | [移位误差](results/summary/blend.csv) · [生成结果](results/summary/blend-e2e.csv) |
| 分块 CacheBlend | [模型前向](policy/blend_runtime.py) · [稀疏注意力](policy/blend_attention.py) · [并发回放](benchmark/blend_concurrent.py) | [单卡汇总](results/summary/blend-concurrent.csv) · [逐题记录](results/summary/blend-qa.csv) |
| 跨卡交接 | [交接与文档隔离](policy/pd_concurrent.py) · [传输检查](benchmark/pd_probe.py) · [双卡回放](benchmark/pd_concurrent.py) | [传输记录](results/summary/pd-probe.csv) · [双卡汇总](results/summary/pd-concurrent.csv) |
| 连续前缀加载 | [加载策略](policy/mp.py) · [取消处理](policy/cancel_connector.py) · [读锁复现](benchmark/cancel_probe.py) | [共享前缀](results/summary/prefix.csv) · [取消与读锁](results/summary/cancellation.csv) |

## 单卡长文档与解码并发

一张卡上已有两条请求在生成，此时插入一条长文档问答。整段 Blend 能更早给出答案，但会让正在输出的请求停顿。把重算拆到多个调度步后，后台 token 间隔 P99 从 **302.8759 ms 降到 65.6131 ms**，问答首响 P95 为 **700.2953 ms**。

TTFT 是从发出问答到收到首个 token 的时间，ITL 是客户端收到相邻 token 的时间差。下文延迟单位均为 ms。全部 ITL 汇总问答和后台流，后台 ITL 只统计已在生成的请求。

| 单卡方案 | 问答 TTFT P50 / P95 | 全部 ITL P99 | 后台 ITL P99 | SLO 达标 | 复用 / 回退 | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全算 + 动态调度 | 943.3002 / 1472.8588 | 67.8755 | 68.1328 | 192/192 | 关闭 | 60.9965 |
| 整段 Blend | 433.5097 / 713.9325 | 141.295 | 302.8759 | 192/192 | 64 / 0 | 65.1703 |
| 分块 Blend + 动态调度 | 444.6425 / 700.2953 | 64.0085 | 65.6131 | 192/192 | 64 / 0 | 61.3683 |

[64 道题](benchmark/blend_data.py)取自 HotpotQA。保留每题的原始文档，用其他题的文章补足长度，再按组换序并替换部分干扰文章。4K、8K、12K 分别有 22、21、21 题。每题先按原顺序入库，启动两路各生成 64 个 token 的后台请求，150 ms 后发出换序问答，生成 32 个 token，评分截到首个结束符。预热和原文入库不计时。

单卡要求每条请求 TTFT ≤ `max(1150 ms, 0.14 ms × 输入 token 数)`，首 token 之后的平均间隔（TPOT）≤ 45 ms。平均间隔达标仍可能出现长停顿。整段 Blend 有 12 条流发生 SSE 事件合并，同一事件中的 token 按同时收到计。

**质量差异。** 分块版 F1 比全算高 0.3718 分，比整段低 3.802 分。和整段相比，6 题降分，2 题升分。8K 子集的 F1 从全算的 55.97 降至 52.36。整体符合相对全算下降不超过 2 分的要求，个别长度仍有损失。整段与分块的差距同时包含重算位置选择和调度的影响。

**分块如何执行**

1. 连接器合并非前缀命中区间。预计能跳过至少 2048 个位置，且节省的计算时间超过取回成本，才启用复用。两组 Blend 在这批高复用输入上都触发了 64 次，无法据此判断低命中时的回退效果。
2. 调度器一次取回文档 KV，写入请求私有的显存页。预留页不推进计算进度。三组都关闭 GPU 自动前缀缓存（APC），单卡目标请求不向文档库回写。
3. 第 0 层完整计算。第 1 层将新 K 和移到新位置的旧 K 转成 FP32，在每块命中位置中选平方差最大的 15% 重算。未命中位置、块末行、普通预填充和解码行全部保留。FlashInfer 按原位置做因果掩码，KV 长度截到当前块末尾。
4. 调度器先给解码和等待过久的请求留配额。重算行按 1 个 token 计，跳算行按 0.3 个计，首次混合步另计搬运成本，每步最多 2048 个 token。分块版共执行 538 个混合步，第 2–27 层少算了 520892 行中的 358363 行投影和 MLP，注意力仍需读取这些位置的 KV。

**复用的边界。** [移位检查](results/summary/blend.csv)中，前后两组互换有 63/64 题命中，逐篇倒序只有 13/64 题命中。两种换序的连续前缀命中都为零。逐篇倒序拆散了跨文档的 256-token 块。240 个移动块中有 237 个起点未对齐 32-token 页，V 逐层一致，K 经 RoPE 重旋转后的最大相对 L2 误差约为 BF16 0.225%、FP8 2.581%。

[单请求实验](results/summary/blend-e2e.csv)关闭分块和 CUDA Graph。8K、12K 的首响中位数分别加速 2.0053 倍和 2.0069 倍，两档各用同一批 16 题，P95 都取样本最大值。原长度的 64 题强制复用时，首响中位数从 147.9792 降到 119.3306，F1 从 70.1849 降至 67.541。改用 V 差异重算 15% 或 20%，F1 分别为 66.291 和 66.9855，损失仍超过 2 分。历史实验中第 1 层全部写回的 F1 为 65.0818，当前入口只保留选中行写回。

## 双卡扩展：DP 混布与 1P1D

两张 RTX 4090 各接一半请求时，问答首响最快。让 GPU 0 负责预填充（P）、GPU 1 负责后续解码（D），后台输出更连贯，代价集中在新问答的前两个 token 之间。

每轮先启动 8 路后台生成，每路 96 个 token，150 ms 后同时发两道问答，各生成 32 个 token。DP 轮询分配，每卡 4 路后台和 1 道题，均用分块 Blend 和 JointScheduler。1P1D 的 8 路后台直接在 D 上启动，P 依次处理两道题。32 轮覆盖同一批 64 题，每次发题时后台 8 路都在解码。

| 双卡方案 | 问答 TTFT P50 / P95 | 全部 ITL P99 | 后台 ITL P99 | 严格 SLO 达标 | 问答 · 后台通过数 | 交接 P50 / P95 | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DP 分块 Blend | 441.2067 / 672.7918 | 59.5174 | 61.7625 | 67/320 | 63/64 · 4/256 | — | 62.8787 |
| 1P1D 全算 | 1260.2732 / 2119.1824 | 24.6764 | 23.8995 | 256/320 | 0/64 · 256/256 | 99.678 / 117.1808 | 63.3247 |
| 1P1D 整段 Blend | 625.5321 / 1052.6215 | 24.3876 | 24.1644 | 256/320 | 0/64 · 256/256 | 131.0244 / 198.909 | 66.093 |

双卡在单卡要求上增加**每条请求 ITL P99 ≤ 50 ms**。按最近秩取分位数，每条流只有 31 或 95 个间隔，因此这一项取该流的最大间隔。两种 1P1D 的严格达标率均为 80%，通过的是全部 256 条后台流。

**首个间隔。** P 返回首个 token，D 等待 KV 写完并读入，再接着生成 31 个 token。客户端首个间隔的中位数在 DP 下是 7.967 ms，在 1P1D 全算和整段 Blend 下分别是 167.467 ms 和 **192.022 ms**。两组的 64 道题都在这里超时。汇总全部 26304 个间隔后，这 64 次停顿落在最慢的 1% 以内，整体 P99 看不出这个问题。

整段 Blend 将 1P1D 的问答 TTFT P95 从 2119.1824 降到 1052.6215，首响达标从 32/64 增至 64/64。两组启用 Blend 的方案都复用了 64 题。整段版 F1 比双卡分块版高 3.2143 分。单卡与双卡负载不同，不能把两轮分差都归因于分块，也无法用固定并发回放推算最大可持续请求率。

**交接路径。** 两张卡跨 NUMA 节点，拓扑为 `SYS`，无 NVLink，双向 P2P 不可用。LMCache MP 经主机 L1 中转。P 完成重算后按完整页表写出 28 层 KV，保留不足 256 个 token 的尾块。每题使用独立的 `cache_salt` 和交接会话，写入和淘汰都不修改原文指纹。两组各恢复全部 520892 个提示词 token，每轮结束时读写锁归零。

表中交接时间从 P 开始写出到 D 读完，包含通知、发起 D 请求和查找，不含 D 的第一步生成。[单次传输检查](results/summary/pd-probe.csv)中，12K 的写出与读入合计从 BF16 的 60.854 ms 降至混合精度的 33.969 ms，混合精度完整交接为 57.108 ms。对象字节数含尾块填充和额外的对齐尾块，不含 PCIe 协议开销。三档混合精度输出共 96 个 token，与同精度单卡逐个一致。每档预热后仅测一次，不能推断并发尾延迟。

## 环境与复现

在 Linux、Python 3.12 和支持 CUDA 13 的驱动上运行。需要 C/C++ 编译器、`uv`、`curl`、`jq` 和 `tmux`。版本见[依赖锁](configs/requirements.lock.txt)和[模型清单](configs/model.lock.json)。代码依赖 vLLM V1 ModelRunner 和 LMCache MP 的内部接口。以下 Bash 命令从仓库根目录执行，`/data` 应为支持直接 I/O 的独立数据盘。再次回放请换用空的运行目录。

```bash
export KVLAB_ROOT=/data/kv-bench
export PYTHONPATH="$PWD"
mkdir -p "$KVLAB_ROOT/data"
bash scripts/setup.sh --install
source scripts/env.sh
python -m ops.gpu_check

curl -fsSL 'https://datasets-server.huggingface.co/rows?dataset=hotpotqa%2Fhotpot_qa&config=distractor&split=validation&offset=0&length=100' |
  jq -c '.rows[].row | .context |= ([.title, .sentences] | transpose)' > "$KVLAB_ROOT/data/phase1_hotpot.jsonl"
qa="$KVLAB_ROOT/data/phase1_hotpot.jsonl"
runs="$KVLAB_ROOT/runs"
```

[安装脚本](scripts/setup.sh)从 ModelScope 下载模型。主实验采用 BF16 权重，KV 第 0 层 BF16，其余 27 层 FP8 E4M3。纯解码用 `FULL_DECODE_ONLY` CUDA Graph，含预填充的步用 eager。12K 原文整段预填充时，给 GPU KV 留 4 GiB 会显存不足，因此两张主表统一每卡预留 2 GiB。主机 L1 单卡 4 GiB，双卡合计 8 GiB。

**单卡**　依次运行全算、整段复用和分块复用。输出目录中的 `summary.csv`、`requests.jsonl` 和 `steps.jsonl` 分别记录汇总、逐题结果和执行步。

```bash
for arm in full whole joint; do
  CUDA_VISIBLE_DEVICES=0 python -m benchmark.blend_concurrent "$arm" "$runs/blend-$arm" --data "$qa" || break
done
```

**双卡**　需要同机两张空闲卡。脚本分别启动两套独立实例或一对 P、D 实例。

```bash
for arm in dp pd pd-blend; do
  python -m benchmark.pd_concurrent "$arm" "$runs/dual-$arm" --data "$qa" || break
done
```

以下命令可单独检查移位、单请求生成和跨卡输出一致性。单请求入口默认按 K 差异重算 15%，可追加 `--v-diff-pct 15` 或 `--v-diff-pct 20`。

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmark.blend_probe "$runs/blend-probe" --data "$qa"
CUDA_VISIBLE_DEVICES=0 python -m benchmark.blend_e2e "$runs/blend-e2e" --data "$qa"
for dtype in mixed bf16; do
  python -m benchmark.pd_probe "$dtype" "$runs/pd-$dtype" --data "$qa" || break
done
```

本地单元测试用 `python -m unittest discover -s tests`。依赖 Linux、原生扩展或未随仓库提供的运行数据的测试会在缺少条件时跳过。

## 其他阶段实验

<details>
<summary>混合精度 KV 与 Mooncake 长上下文调度</summary>

**精度与 SSD 读回**

[HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) 取前 64 道符合长度限制的题。首次生成后清空 GPU 和 L1，再逐题验证 SSD 命中。下面两种混合配置都只在第 0 层保留 BF16。[精度实验](results/summary/precision.csv)固定 GPU KV 和 L1 各 4 GiB，每块 256 个 token。

| KV 精度及后端 | GPU 容量（tokens） | 每块字节数 | 首次 / 读回 F1 | TTFT P95 | ITL P99 | 达标请求 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 · FlashAttention | 74896 | 14680064 | 67.3389 / 67.3389 | 6161.597 | 87.033 | 202/512 |
| 混合 FP8 · FlashInfer | 144608 | 7602176 | 66.2495 / 63.9659 | 1827.585 | 68.989 | 415/512 |
| 全 FP8 · FlashInfer | 149792 | 7340032 | 8.8784 / 10.3922 | 1658.526 | 69.649 | 53/64 |
| 全 INT4 · Triton | 281968 | 3899392 | 0.4976 / 0.1116 | 6336.870 | 116.904 | 16/64 |
| 混合 INT4 · Triton | 256576 | 4284416 | 50.9502 / 50.6486 | — | — | — |

BF16 和混合 FP8 在 1.5 请求/s 下回放完整窗口，均未达到 95% 的延迟达标率。两组的注意力后端和布局也有变化，混合 FP8 使用 32-token 页。全层 FP8 和全层 INT4 的短窗口只有 64 条，不能直接与 512 条对比。保留第 0 层能挽回部分 INT4 精度，但仍低于混合 FP8。混合 INT4 只测了质量，性能未知。

[读回复查](benchmark/recall.py)对第 9、25、48 题使用等长的 GPU 和 SSD 前缀，预算 512 和 2048 下两条路径的答案、前三候选和分数一致。预算 512 时，第 25 题只用 GPU 前缀也出现首 token 分数并列。现有证据不足以把读回后的分差归因于 SSD 恢复。

**Mooncake 回放与时限**

[Tool and Agent 轨迹](https://github.com/kvcache-ai/Mooncake/blob/main/FAST25-release/README.md)只用于计时。合成 token 保留原长度和完整 512-token 块的共享关系，输入与输出合计不超过 16384 个 token。按原始 3 秒时间桶等距安排请求，再按目标速率缩放。前 128 条预热，后 512 条计分。

上表沿用固定首响时限 1150 ms。[空载复查](benchmark/idle.py)发现，41 条至少还要计算 9300 个 token 的请求中，单请求、预算 2048 时仍有 32 条超时。按单位 token 耗时 P95（0.1158 ms）留约 20% 余量，下表改用 TTFT ≤ `max(1150 ms, 0.14 ms × 参考未命中 token 数)`，TPOT 仍要求 ≤ 45 ms。所有方案共用[冻结的命中长度](configs/mooncake-reference.jsonl)，因此同一批请求在两张表中的达标数不同。

[容量测试](results/summary/scheduler.csv)要求至少 487/512 条达标，且等待首个 token 的队列没有持续增长。按到达时间四等分，若后三区间平均待首响数连续上升，且末段比首段多 1 条以上，判定为持续积压。下表延迟和达标数取 1.5 请求/s 的完整窗口，最高通过档单独测量。

| 每步预算 | 最高通过档（请求/s） | TTFT P95 | ITL P99 | 达标数 | 短剩余 TTFT P95 | 长输入 TTFT P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1.0 | 1827.585 | 68.989 | 445/512 | 1248.583 | 2319.792 |
| 1024 | 1.0 | 1618.525 | 123.771 | 456/512 | 1105.583 | 2080.103 |
| 2048 | 1.0 | 1629.288 | 224.394 | 458/512 | 1007.538 | 1979.151 |
| 动态 | 1.0 | 1837.082 | 69.669 | 468/512 | 620.314 | 3038.71 |

所有方案都通过 1.0 请求/s，**均未通过 1.25 请求/s**。容量回放出现第 26 条超时后停止提交，未跑完的窗口不报延迟分位数。对 160 条剩余计算量不超过 512 个 token 的请求，动态调度比最快静态档少等 38.4%（P95）。41 条长输入等得更久，整体首响与容量都未超过最佳静态档。同轮动态调度的首次 / 读回 F1 为 63.5194 / 62.4778，也低于静态 512。

**调度规则**

vLLM 先给运行中的请求分配 token，长预填充可能占满本步预算。调度器先保留解码，再看等待队列前 16 条，给缓存就绪的短请求留出完成所需的预算。被超越 8 次或等待达到约一半首响时限的请求获得保护。正在查询或异步加载时预留 1 个 token，让原生循环可以继续检查。

没有解码时每步最多处理 2048 个 token。混合步按预填充位置、解码数量和上下文长度估时，以 128 个 token 为步长选档。长请求按首响截止时间排序，保底预算最高为 512。另试过对仍可能按期完成的长请求将目标放宽至 88 ms。两次完整回放只触发 4 步和 3 步，1.25 请求/s 时仅 480/512 达标，1.5 请求/s 时长输入 P95 增至 3226.945 ms，默认关闭。

**复现**　沿用上文的环境和运行目录。精度测试不传 `--reference`，容量测试将 `--rate` 换成相应档位并追加 `--capacity`。

```bash
curl -fsSL https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/toolagent_trace.jsonl \
  -o "$KVLAB_ROOT/data/toolagent_trace.jsonl"
data="$KVLAB_ROOT/data"
python -m benchmark.precision bf16 "$runs/bf16" --data "$data" --count 512 --rate 1.5
python -m benchmark.precision fp8 "$runs/mixed" --data "$data" --keep-first --count 512 --rate 1.5
python -m benchmark.precision int4 "$runs/int4-first" --data "$data" --keep-first --quality-only

args=(--data "$data" --keep-first --attention-backend FLASHINFER
      --count 512 --rate 1.5 --reference configs/mooncake-reference.jsonl)
for b in 512 1024 2048; do
  python -m benchmark.precision fp8 "$runs/static-$b" "${args[@]}" --budget "$b" --step-times || break
done
python -m benchmark.precision fp8 "$runs/joint" "${args[@]}" --dynamic
```

用 `--floor-from configs/mooncake-reference.jsonl --budget 2048` 替换 `--dynamic` 可复查长输入下限，替换为 `--recall --budget 512` 可复查读回差异。

</details>

<details>
<summary>调度器消融、CPU 开销、预测误差与 max_tokens 边界</summary>

**队列和预算各自的作用**

[消融实验](results/summary/scheduler-ablation.csv)使用上一节的 1.5 请求/s 窗口。静态两档和原版联合调度沿用历史记录，另外四组各跑一次。每组独占一张卡，两个进程按 NUMA 节点绑定 CPU，共用数据盘。短剩余和长输入列均为 TTFT P95。

| 调度方式 | 短剩余 | 长输入 | 全部 TTFT P95 | ITL P99 | TPOT 超时 | 达标数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Static-512 | 1248.583 | 2319.792 | 1827.585 | 68.989 | 15 | 445/512 |
| Static-2048 | 1007.538 | 1979.151 | 1629.288 | 224.394 | 18 | 458/512 |
| QueueOnly-512 | 692.211 | 2542.906 | 1813.723 | 70.614 | 28 | 446/512 |
| BudgetOnly | 1256.211 | 2436.378 | 1848.513 | 69.832 | 0 | 452/512 |
| FixedTarget-64 | 740.375 | 2705.867 | 1852.041 | 71.901 | 31 | 438/512 |
| SlackHysteresis | 693.561 | 3086.943 | 1923.973 | 70.863 | 3 | 456/512 |
| Full-Joint | 620.314 | 3038.71 | 1837.082 | 69.669 | 0 | 468/512 |

同样给 512 个 token，只调整队列和预留配额（QueueOnly-512）就能让短请求更早得到服务，但 TPOT 超时从 15 条增至 28 条。保留原生 FCFS、只用动态预算（BudgetOnly）时，TPOT 超时为 0，短请求首响与静态 512 接近。固定 64 ms 目标（FixedTarget-64）仍按上下文长度调整预算，11.8047% 的混合步低于 512 个 token，仍有 31 条 TPOT 超时。

**自然结束**

原版用 `max_tokens` 估计还剩多少步能追回时间。实际回答远短于输出上限时，它会高估余量。SlackHysteresis 改用 `clamp(44 + 已积累余量 + 16, 36, 64)`，不读输出上限。HotpotQA 每轮并发 8 题，共 8 轮，统一设 `max_tokens=1024`、`ignore_eos=False`，两组均有 64 题自然结束。

| 自然结束 | 目标低于 64 ms 的混合步 | ITL P99 | TPOT 超时 | TTFT P95 |
| --- | ---: | ---: | ---: | ---: |
| Full-Joint | 0/129（0%） | 67.445 | 47/64 | 1343.973 |
| SlackHysteresis | 135/147（91.8367%） | 67.167 | 29/64 | 1540.612 |

新规则恢复了下调目标的能力，TPOT 超时少了 18 条，但首响变慢。定长窗口也比原版少通过 12 条，低于 512 个 token 的混合步占 40.6851%。因此保留原版默认实现。自然结束下的输出上限依赖仍是已知局限。

**调度开销与预测误差**

预热 128 条后，取相同的 64 条请求，在 `schedule()` 入口和出口计时。关闭预算日志，退出时一次写入样本。占比的分母是[活跃引擎步](profiling/step_trace.py)总时长，扣除空闲和异步重叠，含主机开销，不能当作纯 GPU 内核时间。

| 调度器 | 非空步数 | P50（μs） | P95（μs） | P99（μs） | 占活跃步总时长 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Static-512 | 2302 | 284.87 | 1659.126 | 3149.882 | 2.5242% |
| Full-Joint | 2261 | 403.431 | 2216.839 | 3665.162 | 3.1584% |

原版联合调度记录了 341 个同时包含预填充和解码的步。按实际分配行数离线回算，发出一步时只用此前已完成的步更新指数移动平均（EMA）。完整公式的 MAE / P95 绝对相对误差为 3.9795 ms / 63.7796%，前缀位置置零后为 5.7826 ms / 66.827%，关闭 EMA 后为 4.2673 ms / 66.8616%。估时有助于选档，单步误差仍可能很大。

[回放入口](benchmark/scheduler_ablation.py)默认使用 GPU 0，下面按组顺序执行。先按上一节准备 Mooncake 和 HotpotQA。

```bash
for arm in static512 joint queue512 budget fixed64 slack; do
  python -m benchmark.scheduler_ablation "$arm" "$runs/ab-$arm" --data "$KVLAB_ROOT/data" || break
done
for arm in joint slack; do
  python -m benchmark.scheduler_ablation "$arm" "$runs/ab-$arm-eos" --eos --data "$KVLAB_ROOT/data" || break
done
```

</details>

<details>
<summary>连续前缀加载、并发准入与取消请求的读锁</summary>

**读盘还是重算**

连续前缀可能横跨主存（L1）与 SSD（L2）。如果第 3 块在 SSD，第 4–7 块在主存，读一块就能多用五块。若第 5 块缺失，同样的读取只能多用两块。每块 256 个 token。[PrefixPlanner](policy/mp.py) 从原生加载计划取出连续的主存前缀，再由 [Selector](policy/core.py) 选择读取范围。默认策略 C 加载最长可用前缀，T 只在能多复用至少五块时读盘。

[共享前缀实验](results/summary/prefix.csv)固定最多 8 条运行序列、每步 512 个 token。两组各 8 个种子，每个种子 256 条请求。达标要求 TTFT ≤ 1150 ms 且 TPOT ≤ 45 ms，Goodput 是每秒完成的达标请求数。

| 策略 | L2 读取量（GiB） | 达标请求 | 再要求每个间隔 ≤ 60 ms |
| --- | ---: | ---: | ---: |
| C | 75.66015625 | 1757/2048 | 1473/2048 |
| T | 64.640625 | 1787/2048 | 1282/2048 |

T 少读了 14.56%，加上逐间隔约束后通过数反而减少。另一次用单请求延迟估算读盘和重算的代价。在并发下，[代价表策略](results/summary/cost-model.csv)减少了 98.65% 的读取量，TPOT P95 从 51.92 增至 73.05，Goodput 下降 54.56%。

**并发准入**

[两个高负载窗口](results/summary/poll-wait.csv)里，有 323 个预取作业在结果发布后至少等 1 秒才被[调度器查询](profiling/poll_trace.py)。运行序列上限由 8 放宽到 16 后只剩 1 个。

[另一批百炼回放](results/summary/admission.csv)每类 4 个窗口、共 1024 条请求。完整加载，固定 `--max-num-seqs 16` 和每步 512 个 token，只把 `--max-num-active-seqs` 从 8 调到 16。对话达标数从 593 增至 1006，API 从 881 增至 1005。Goodput 分别提高 70.32% 和 14.50%。到达时间预先给定，两组总吞吐变化都小于 0.4%，这些数据不能证明容量同幅增加。

**取消与读锁**

请求命中后、分配 GPU 块之前断开，原连接器可能留下读锁。[复现用例](results/summary/cancellation.csv)让两个请求共享 31 个块。取消第一个请求后，第二个仍能取回 7936 个 token。等第二个完成，原连接器仍有 31 个对象带锁，[本地连接器](policy/cancel_connector.py)为 0。两次生成的 8 个 token 一致。服务入口使用本地连接器，性能实验使用原连接器。[释放逻辑](policy/cancellation.py)同步等待 RPC，只验证过单个 MP Server、TP=1。

**复现**　按上文安装后，数据盘再留出至少 65 GiB。服务检查生成一次后退出，换成 `--arm T` 可检查阈值策略。批量回放由 tmux 在后台执行。

```bash
python -m ops.serve --arm C --active 16 --check
python -m benchmark.cancel_probe cancel01
bash scripts/study.sh smoke active-smoke
bash scripts/study_status.sh smoke
```

共享前缀、百炼与[批预算对照](results/summary/budget.csv)分别使用 `bash scripts/study.sh prefix resource-check`、`bash scripts/study.sh replay active-chat active-api` 和 `bash scripts/study.sh budget budget-sweep`。每次在上一组结束后启动，换用新的运行名。

[百炼轨迹](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/tree/5f7439c51ec248a0c585f7d90a41a6f57773b912)回放以合成 token 保留匿名块共享关系、请求长度和相对到达时间。仓库提供[采样脚本](ops/prepare_bailian.py)与[回放窗口](configs/bailian/)。数据集许可和修改说明见 [LICENSE](configs/bailian/LICENSE.txt) 与 [NOTICE](configs/bailian/NOTICE.txt)。

</details>
