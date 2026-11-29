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
