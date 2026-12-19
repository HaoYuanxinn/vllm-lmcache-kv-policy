# vLLM / LMCache 分层 KV Cache 实验

这个项目给 LMCache MP 加了一个[预取策略](policy/mp.py)。当一段 KV 缓存分散在主存和 SSD 上时，策略根据读盘能多复用多少个 token，决定是等 SSD，还是让 vLLM 重算。

例如，下面两条请求的第 3 块都在 SSD 上。每块 256 个 token，L1 是主存，L2 是 SSD，`-` 表示两层都没命中。

```text
         1    2    3    4    5    6    7
A       L1   L1   L2   L1   L1   L1   L1
B       L1   L1   L2   L1    -   L1   L1
```

同样读一块，A 能多复用 5 块，B 只能多复用 2 块。B 的第 5 块缺失，后面两块接不上这段前缀。

默认策略 `C` 加载最长可用前缀。策略 `T` 只在能多复用至少 5 块时读盘，所以 A 读盘，B 从第 3 块开始重算。[PrefixPlanner](policy/mp.py) 调用一次原生 `plan_load`，从返回的计划中提取连续的 L1 前缀，再由 [Selector](policy/core.py) 选择加载范围。

## 运行

测试环境为单张 RTX 4090、Qwen2.5-7B-Instruct BF16、vLLM 0.33.0、LMCache 0.5.9。插件依赖这两个版本的内部接口。只跑基础测试可用 Python 3.12 执行 `python -m unittest discover -s tests`。

GPU 实验需要 Linux、支持 CUDA 13 的驱动、C/C++ 编译器、`uv`、`curl` 和 `tmux`。把 `KVLAB_ROOT` 设在支持直接 I/O 的独立数据盘上，安装后至少留出 65 GiB 用于回放。

```bash
export KVLAB_ROOT=/data/kvlab
mkdir -p "$KVLAB_ROOT"
bash scripts/setup.sh --install
source scripts/env.sh
python -m ops.gpu_check
python -m ops.serve --arm C --active 16 --check
```

安装脚本从 ModelScope 下载模型。`--check` 完成一次生成后退出。去掉它，服务默认在 `http://127.0.0.1:8000/v1` 运行 10 分钟，模型名为 `qwen-kvlab`。用 `--arm T` 切换到阈值策略。

服务退出后可先跑一次短回放，共 4 组，每组计时 32 条请求。

```bash
bash scripts/study.sh smoke active-smoke
bash scripts/study_status.sh smoke
```

任务在 tmux 中运行，汇总表写入 `$KVLAB_ROOT/series/smoke/analysis/active-smoke/service.csv`。完整实验也使用 GPU 0，每次跑一组。

| 实验 | 命令 |
| --- | --- |
| 共享前缀 | `bash scripts/study.sh prefix resource-check` |
| 百炼轨迹 | `bash scripts/study.sh replay active-chat active-api` |
| [每步 token 预算](results/summary/budget.csv) | `bash scripts/study.sh budget budget-sweep` |

## 实验结果

Goodput 指每秒完成的达标请求数。这里要求首 token 延迟（TTFT）不超过 1,150 ms，后续平均每 token 耗时（TPOT）不超过 45 ms。

### 读盘与重算

[共享前缀实验](results/summary/prefix.csv)固定最多 8 条运行序列、每步 512 个 token。两种策略各跑 8 个种子，每个种子 256 条请求。

| 策略 | L2 读取量 | TTFT P95 | TPOT P95 | Goodput（请求/s） |
| --- | ---: | ---: | ---: | ---: |
| C | 75.66 GiB | 1,797 ms | 43.48 ms | 1.692 |
| T | 64.64 GiB | 1,722 ms | 43.86 ms | 1.721 |

T 少读了 14.56%，但流式输出的停顿更明显。如果再要求整条回答中相邻两次输出的间隔都不超过 60 ms，C 有 1,473 条达标，T 只有 1,282 条。

另一次实验用单请求延迟估算读盘和重算的代价。在并发负载下，[代价表策略](results/summary/cost-model.csv)省掉了 98.65% 的 L2 读取量，TPOT P95 却从 51.92 ms 升到 73.05 ms，Goodput 下降 54.56%。

### 调度等待

预取完成后，请求有时还要等很久才轮到调度器检查。在[两个高负载窗口](results/summary/poll-wait.csv)中，运行序列上限为 8 时，有 323 个预取作业从结果发布到查询成功至少等了 1 秒。放宽到 16 后只剩 1 个。相关时间戳由 [poll_trace.py](profiling/poll_trace.py) 记录。

下面是[另一批百炼轨迹](results/summary/admission.csv)的结果，每类 4 个窗口、共 1,024 条请求。使用完整加载，固定 `--max-num-seqs 16` 和每步 512 个 token，只把 `--max-num-active-seqs` 从 8 调到 16。

| 轨迹 | TTFT P95 | 达标请求数 | Goodput（请求/s） |
| --- | ---: | ---: | ---: |
| 对话 | 14.86 → 0.92 s | 593 → 1,006 | 0.216 → 0.368 |
| API | 3.73 → 0.52 s | 881 → 1,005 | 0.922 → 1.056 |

对话和 API 的 Goodput 分别提高 70.32% 和 14.50%。回放时请求按预定时间到达，两组总吞吐的变化均小于 0.4%。

## 取消请求时的读锁

请求查到缓存命中后，如果在分配 GPU 块之前断开，原连接器可能留下读锁。运行 `python -m benchmark.cancel_probe cancel01` 可复现这个时序，每次运行换一个名字。

[测试](results/summary/cancellation.csv)让两个请求共享 31 个块。取消第一个请求后，第二个仍能取回全部 7,936 个 token。等第二个也读完，原连接器还有 31 个对象带读锁，[本地连接器](policy/cancel_connector.py)为 0。两次生成的 8 个 token 完全一致。

`ops.serve` 使用本地连接器，上面的性能实验使用原连接器。[释放逻辑](policy/cancellation.py)会同步等待 RPC，目前只在单 MP、TP=1 下验证过。

## 数据来源

[百炼轨迹](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/tree/5f7439c51ec248a0c585f7d90a41a6f57773b912)回放使用合成 token，保留匿名块共享关系、请求长度和相对到达时间。仓库提供[采样脚本](ops/prepare_bailian.py)、[回放窗口](configs/bailian/)和[汇总数据](results/summary/)。数据集许可及修改说明见 [LICENSE](configs/bailian/LICENSE.txt) 和 [NOTICE](configs/bailian/NOTICE.txt)。
