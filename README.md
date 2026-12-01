# DocCache Phase 11

这是独立的 Phase 11 实验分支。运行脚本沿用 Phase 9 的 Mistral、LMCache 和 ProphetKV 实验环境。

## 复现

在 AutoDL 上从 `/root/autodl-tmp/mfo/phase11` 运行。脚本默认使用上一级目录下的 `.venv`、`LMCache-99eb7d15`、`models/Mistral-7B-Instruct-v0.2` 和 `phase9-20261201`。Phase 9 目录须包含 `cohort.json`、`scheduled.py` 和 `packed_connector.py`。使用空的探针输出目录和新的集成运行 ID，保留以往运行。运行样例使用 BF16、256 token 每个 Extent、3 GiB 初始 Extent 配额及 60 秒访问窗口。容量可由 `VersionStore(..., capacity=...)` 指定。

```bash
bash scripts/run_probe.sh
bash scripts/run_remote.sh reproduction_01
../.venv/bin/python scripts/export_results.py --raw raw --run-id reproduction_01 --output phase11_results.csv
```

仅运行存储、故障注入和调度单元测试时无需 GPU、Torch 或 vLLM。

```bash
PYTHONPATH=scripts python -B -m unittest discover -s tests -v
```

## 实现入口

- `scripts/exact_suffix.py` 使用原模型的投影和 RoPE，以及 LMCache FlashAttention 的不同 Q/K 长度接口，在每层把共享前缀与新后缀组成注意力的 K/V。
- `scripts/versions.py` 用 SQLite 一次提交版本路径和 READY 状态。一个文件最多存储 256 token。删除路径后按实际引用检查能否删除文件。读租约和用于构建的父版本 pin 共用淘汰锁。
- `scripts/build.py` 读取后核验 Extent 内容的 SHA-256，再重组租约中的独立文档 KV。只为新后缀创建 Extent。遇到前缀损坏或读取失败时重新全量构建。
- `scripts/refresh.py` 用一个刷新线程按最近 60 秒的访问次数排序，同热度按入队顺序。当前刷新从读前缀到提交为一个不可抢占段。新到达的前台先于下一次后台刷新获得执行许可。
- `scripts/online.py` 在请求入口按显式版本和 token IDs 获取读租约。版本缺失时用当前请求的 token 序列执行完整 Prefill。READY 时将读出的独立文档 KV 提供给 Phase 9 ProphetKV 的 GPU 双遍复用。省略版本存储参数即可走 Phase 9 静态缓存。

接入范围为进程内单 vLLM 执行器。所有参与测试的在线请求通过同一个前台入口。版本存储目录由单进程独占，恢复会清理该目录中的孤儿 KV 文件。在线版本缓存通过 Python 装载文件，读取数据可能来自 Linux Page Cache。实验中的物理占用依据 Extent 文件实际分配量计量。
