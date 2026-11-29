# DocCache 多 Session 并发实验

## 驱动和对照

`session_benchmark.py` 在同一个 vLLM V1 engine 中同时提交所有 Session 的
首个请求，再运行 `step()`。某个 Session 的请求结束后，该 Session 取得
轨迹中的下一条请求。批次内的请求同时在途，可由 vLLM 连续批处理。
端到端计时覆盖这个引擎入口到客户端观察到的输出。实验使用进程内驱动，
不计 HTTP 网络时间。总轨迹长度固定，因此不同 Session 数量可以比较同一
段冷启动轨迹。并发上限、实际最大值、每次 step 的平均在途请求数和每个
请求的 Session 标识都记录在输出中。

- Full Prefill 使用 vLLM 原生前向。
- LMCache 使用相同模型上的普通 chunk KV 和本地 CPU 后端。
- CacheBlend 使用同一 CPU 后端与既有分隔符分段、层式加载和融合路径。
- DocCache 使用独立文档 KV、NVMe 数据盘及文档级 CacheBlend。每轮创建
  独立的测试缓存目录，结束后释放该目录。运行时使用 Phase 3 的基线设置。

各策略复用完全相同的 Prompt token IDs、文档区间、模型、精度和解码配置。
关闭 vLLM 自身 prefix cache，固定两个 CacheBlend 路径的重算比例为 100%。
该配置用于检验同等质量的吞吐，并在输出中实际比较 EM/F1。

## 负载和缓存

每条轨迹由相同 seed 生成。每个请求含 2～5 篇位置可变的文档。合成文档由
可追踪的档案编号、短答案事实和固定长度背景组成，去重按编号及完整 token
执行。记录唯一文档、理论重复率、真实跨 Session 重复率和 DocCache 命中。
均匀轨迹均匀抽已有文档，Zipf 轨迹按首次出现顺序的倒数抽取。
正式运行固定 512 token/篇，长度变化由独立的 `--doc-tokens` 控制。

冷启动每轮从空目标缓存开始。有限预热组使用同一轨迹前四条请求预建
实际访问的文档或 chunk。固定轨迹上的全部正式请求都计入测量，不将
预建时长并入暖缓存 TTFT。Full Prefill 没有预建数据缓存步骤。
以 `/proc/self/io` 的物理字节和 `/sys/block/md0/stat` 的块设备计数
辅助区分页缓存；允许内核页缓存自然保留。没有执行全局 drop_caches。

16 Session 每个 100 请求时，若平均 3.5 篇、512 token/篇、20% 重复，
单轮约有 4,480 篇不同文档，按 64 MiB/篇约需 280 GiB 的持久化空间。
测试数据盘的可用空间约 16 GiB。实测因此使用固定长度短轨迹；
脚本可通过 `--requests-per-session` 指定请求量。
短轨迹能定位本配置的并发表现，较长稳定期和 P99 需要更多样本。

## 指标与部署判断

`session_report.py` 输出逐配置汇总、吞吐门槛和冷启动回本表，以及五张图。
吞吐是每轮 requests/s 的中位数；TTFT、E2E 和排队 P95 从该配置的
逐请求样本汇总。系统计数包括进程 CPU 和物理读写、GPU 利用率、显存峰值、
块设备读写和 IOPS。显式 KV 字节按 BF16 Mistral 的张量布局计算，独立
Prefill 次数与重算 token 数来自 worker 日志。

部署门槛定义为每个已配对的重复轮次吞吐均高于 Full Prefill，P95 TTFT
最多增加 20%，同时 EM 和 F1 各下降不超过 5 个百分点。吞吐交叉点仅在
实测配置内认定，未覆盖的范围不外推。冷启动回本点比较相同轨迹中
完成相同请求数的累计时间，并要求其后的已观测点持续领先。

## 复现

```bash
for strategy in full doccache lmcache cacheblend; do
  python examples/blend_kv_v1/session_benchmark.py \
    --strategy "$strategy" --model /path/to/Mistral-7B-Instruct-v0.2 \
    --output /tmp/session-results --ssd /mnt/ssd/session-kv \
    --requests 16 --repeats 2 --core-matrix
done
python examples/blend_kv_v1/session_report.py /tmp/session-results /tmp/session-figures
```

## RTX 4090 核心实测

Mistral-7B-Instruct-v0.2、BF16、vLLM 0.10.0。50 个配置、四种策略、
每配置两轮、每轮固定 16 条请求，共 6,400 条正式记录。所有轮次均达到
设定的最大在途数，四种策略的合成代码词题 EM/F1 都为 100%。

| Zipf、80% 轨迹重复、有限预热、16 Session | req/s | TTFT P95 | GPU 利用率采样 |
| --- | ---: | ---: | ---: |
| Full Prefill | 5.18 | 3.05 s | 81% |
| LMCache | 7.04 | 2.22 s | 94% |
| CacheBlend | 4.72 | 3.34 s | 91% |
| DocCache | 2.28 | 6.97 s | 52% |

该组 DocCache 实际命中率为 89.3%，进程观测到的物理读取量为零。
DocCache 相对 Full Prefill 的最高吞吐比为 0.470，出现在均匀分布、
80% 重复、有限预热、1 Session。50 个配置均未达到吞吐持平，
40 轮配对冷启动均未在 16 请求的观测窗口内回本。16 Session 冷启动
首波最多有 45 次重复文档访问，整个单 worker 测试观测到的重复独立
Prefill 次数为零。

16 Session、均匀分布、50% 重复的有限预热组，DocCache 每请求的
读盘与校验、独立 Prefill、写盘和融合分项中位数约为 103、118、290
和 197 ms。各分项中位数不能直接相加。H2D 单独使用 CUDA event
校准，Zipf 80% 的 16 请求试验每轮显式搬运 3.5 GiB，1 Session
和 16 Session 的事件区间合计分别为 716.6 和 691.3 ms。
GPU 利用率及物理读取计数显示，当前路径的瓶颈包含逐请求同步准备、
页缓存扫描、H2D 和全量融合。冷启动中的同步写入会增加这一开销。

补充全命中对照使用 Zipf 80%、16 Session、固定 64 条请求和两轮。
DocCache 预建全部目标文档，实测 100% 命中且两轮物理读取量为零。
吞吐为 2.66 req/s，对照 Full Prefill 为 5.31 req/s。两者 F1 都为
100%，TTFT P95 分别为 6.39 和 2.50 秒。这个较长的全命中对照排除了
正式请求中的独立 Prefill 和 SSD 写入对吞吐差距的影响。

另在专用的 16 请求全命中试验中，只对本轮新建缓存文件请求内核释放页缓存。
进程和块设备均记录到约 704 MiB 物理读，文档缓存仍为 100% 命中。
文档命中率与底层物理读是独立指标。该轮同时开启 H2D 校准，未用于主矩阵排名。
