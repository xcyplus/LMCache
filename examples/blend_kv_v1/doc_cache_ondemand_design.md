# DocCache 按需文档 KV 实施审查

基线为 `embed_url_1025_AI` 的 `35bc074f`。开发分支为
`rag_doc_cache_ondemand`。本地 vLLM 参考仓库为 `v0.10.0-local` 的
`6d8d0a24c`。

## 基线调用链

| 环节 | 已核对的入口与行为 |
| --- | --- |
| URL 和请求 | `UrlSegmentTokenDatabase` 从 `rag_db_path` 载入 URL 和文本，按 token 序列匹配 Prompt。已有 `set_request_urls` 可引导匹配，但它接受 URL 列表，跨度仍由 token 库推断。现有 `hash_to_url` 每个 chunk hash 只保留一个来源。 |
| 请求调度 | `LMCacheConnectorV1Impl.get_num_new_matched_tokens` 以连续命中的 prefix 长度告知 vLLM。worker 的 `start_load_kv` 根据该长度切片，再调用 `LMCBlender.blend`。 |
| 缓存读取 | `LMCacheEngine.retrieve_layer` 按请求 token 切块，在首个缺失 chunk 停止，再将各层的 memory objects 和区间交给 GPU connector。 |
| SSD | `LocalDiskBackend` 已有逐块读写、LRU 和 pin。它通过进程内字典发现 chunk，直接写块文件，无法在重启后发现一篇完整文档或确认各层已提交。 |
| 位置与融合 | `VLLMBufferLayerwiseGPUConnector.batched_to_gpu` 用 `old_positions` 和目标位置调整 RoPE，再装入请求的 paged KV。 `LMCBlender.process_qkv` 在检查层选择高差异 token；当前稀疏 query 交给连续 FlashAttention，需要验证掩码是否使用了每条 query 原始的位置。 |
| 独立 Prefill | vLLM 的普通 `generate` 要求 `max_tokens >= 1`。LMCache 自带的 `LMCLlamaModel.compute_layer` 已能在 worker 中执行逐层前向，但基线依赖 blender 处理 RoPE，且没有导出 KV 的入口。 |
| 现有原型 | `embed_ssd_doc` 已演示 worker 就地 Prefill 捕获、临时文件发布和按原位置选取因果注意力。可参考这些切入点。该版本将损坏数据按 miss 处理，模型身份限制也不足以覆盖配置变化，仍需实现版本隔离、请求生命周期和容量管理。 |

## 建议的单文档实现

1. 在请求元数据中携带 `document_id` 和 Prompt 的半开 token 区间。先校验边界及非重叠，直接取区间内的最终 token IDs 构建文档版本。有多个来源时，每个文档 ID 独立保留。URL 推断可在后续作为兼容入口。
2. 在 LMCache worker 内为现有 Llama 逐层前向增加独立捕获分支。用文档 token 和从零开始的位置，执行模型原生 RoPE 与连续因果注意力，逐层捕获应用 RoPE 后的 K 和原始 V。校验上下文长度、层数、token 覆盖、dtype 和布局。
3. 使用独立的 SSD 目录和文档键。键包含格式版本、文档 ID、完整 token 序列的稳定摘要，以及模型权重版本、模型配置、RoPE 和 KV 布局。第一版可以沿用原型的逐层张量格式，通过同目录临时文件发布整份 KV，校验元数据和数据完整性，并能在新进程中打开。将缺失、读失败、损坏和写失败分别报告。后续容量管理以完整文档为单位。
4. 将文档原始 KV 复制到当前请求的融合缓冲区，保留文档内位置供 RoPE 重定位。非文档位置必须重算，文档位置按 CacheBlend 的比例选择。稀疏 query 的因果掩码使用原始 Prompt 位置。适配结果只写入当前请求的 paged KV 或现有请求缓存。
5. 首次尝试使用一个 eager Llama worker、常规 RoPE、原模型 dtype、TP/PP 为 1、禁用 vLLM prefix cache，并让完整 Prompt 在同一个调度步处理。用适配后的前缀继续 vLLM 推理，保留最后一个 Prompt token 供正常计算与采样。先验证调度元数据和 slot 映射，再决定是否需要改动 vLLM。

预计修改 LMCache 的 `vllm_v1_adapter.py`、lookup 元数据传递、`compute/models/llama.py`、
`compute/blend/blender.py`、`compute/attention/flash_attn.py` 和
`gpu_connector.py`，以及配置和示例入口。新增 `DocumentKVStore` 管理文档身份、
持久化和读写验证，后续再增加 single-flight、引用计数和 LRU。现有 URL chunk
缓存、普通 CacheBlend 和后台刷新代码继续沿用各自入口。

## 验证顺序

1. 在同一模型上比较独立捕获与 vLLM 完整 Prefill 的逐层 K/V，核对形状、误差和位置。比较搬移后的 K 与目标位置下的 RoPE 结果，并将稀疏因果注意力结果与显式掩码参考结果对比。
2. 对单文档执行首次请求、同进程重复请求和重启后重复请求。核对独立构建次数、SSD 读取次数，并比较融合前后的 SSD 文件摘要。
3. 验证混合命中、相同文档在不同位置、非文档间隔、内容更新及并发和异常路径。测试现有入口包括 `tests/v1/test_token_database.py`、`tests/v1/test_cache_engine.py`、`tests/v1/test_gpu_connector.py` 和 `tests/v1/storage_backend/test_local_disk_backend.py`。
4. 通过以上检查后，用 `run_trace_experiment.py` 的固定轨迹作回放参考，比较完整 Prefill、直接复用和 CacheBlend 的 EM/F1、TTFT、独立 Prefill 与 SSD 读写耗时、以及重算 token 数。

本阶段完成静态审查。当前 Windows 环境只找到 Microsoft Store 的 Python
启动别名，未找到 `nvidia-smi`，WSL 没有已安装的发行版。测试和性能均未运行。
需要在具备 vLLM、CUDA、模型权重和 SSD 路径的环境进行真实闭环验证。

## Phase 1 单文档入口

在 Linux/CUDA 环境中，使用支持标准全维 RoPE 的未量化 Llama 模型。将
`LMCACHE_DOCUMENT_KV_DIR` 指向 SSD 目录，并设置
`LMCACHE_DOCUMENT_KV_MODEL_VERSION` 为实际权重版本，例如不可变的模型提交 ID。
Hugging Face 模型有已解析的提交 ID 时可以省略模型版本变量。本地权重更新时
需要同步更新该变量。省略目录变量时按原有 LMCache 配置运行。

```bash
export VLLM_USE_V1=1
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export LMCACHE_ENABLE_BLENDING=true
export LMCACHE_USE_LAYERWISE=true
export LMCACHE_DOCUMENT_KV_DIR=/mnt/ssd/doc-kv
export LMCACHE_DOCUMENT_KV_MODEL_VERSION=checkpoint-v1
```

```python
from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig

llm = LLM(
    model="/models/llama",
    enforce_eager=True,
    enable_prefix_caching=False,
    worker_cls="lmcache.integration.vllm.document_kv_worker.DocumentKVWorker",
    kv_transfer_config=KVTransferConfig(
        kv_connector="LMCacheConnectorV1", kv_role="kv_both"
    ),
)
tokenizer = llm.get_tokenizer()
prefix = tokenizer.encode("Document:\n", add_special_tokens=True)
document = tokenizer.encode("Paris is the capital of France.", add_special_tokens=False)
suffix = tokenizer.encode("\nQuestion: What is the capital of France?\nAnswer:", add_special_tokens=False)
params = SamplingParams(
    temperature=0,
    max_tokens=8,
    extra_args={
        "kv_transfer_params": {
            "lmcache_document": {
                "document_id": "france",
                "start": len(prefix),
                "end": len(prefix) + len(document),
            }
        }
    },
)
llm.generate([{"prompt_token_ids": prefix + document + suffix}], params)
```

应用应提供最终 token 序列和其中的半开区间。调度端给文档请求预留
完整前缀的 KV slot，worker 在 vLLM 计算最后一个 Prompt token 前填满
这些 slot。`DocumentKVWorker` 在权重加载后注册模型，通过 vLLM 的
`worker_cls` 扩展点接入。

磁盘以文档为单位保存逐层连续 KV 张量和校验和。读路径通过稳定键定位文件，
可以跨进程重启使用同一目录。CacheBlend 用当前请求的 GPU 缓冲区融合，
请求级中间结果保留在 GPU paged KV 中。文档请求中其余 token 在融合时重算。
日志里的 `hit`、`read_ms`、`prefill_ms`、`write_ms`、`blend_ms` 和
`selected_tokens` 可用于区分构建与复用开销。

以下命令从仓库根目录运行。

```bash
python -m pytest --noconftest tests/v1/test_document_kv_store.py
LMCACHE_TEST_DOCUMENT_MODEL=/models/llama python -m pytest --noconftest -s tests/v1/test_document_kv_vllm.py
```

CUDA 测试覆盖同文档跨 Prompt 位置、首次写入与随后命中、原始文件保留，
并在全量重算下对比普通 Prefill 的贪心首 token。

## Phase 2 多文档入口

将请求参数中的 `lmcache_document` 换为 `lmcache_documents`，提供所有
文档在最终 Prompt 中的半开 token 区间。例如下面的两个区间之间可包含
任意非文档文本。

```python
extra_args = {
    "kv_transfer_params": {
        "lmcache_documents": [
            {"document_id": "B", "start": 30, "end": 48},
            {"document_id": "A", "start": 6, "end": 22},
        ]
    }
}
```

区间列表允许乱序，调度端按 Prompt 位置排序并拒绝空列表、越界及重叠。
两种参数形式择一使用。文档需要共同覆盖至少一个最终 token 之前的位置。
最终 token 仍由 vLLM 的正常推理路径计算。

worker 按每个区间的完整 token 序列及文档 ID 计算缓存键。相同键在一次请求内
只读取或构建一次，所有出现位置各自加载。不同文档可同时命中和缺失。各层 GPU
缓冲区覆盖整个 Prompt 前缀，各段 K 从文档内位置重定位到该段的 Prompt 位置。
CacheBlend 使用整条前缀，重算非文档 token，并从所有文档 token 合计选取待重算
位置。首层已完整计算，直接保留当前请求的 K/V。稀疏注意力以各 query 的
原始位置做因果屏蔽。全部位置参与重算时使用原生的全长 FlashAttention。
融合后的 KV 写入请求的 GPU 缓冲区。文档原始文件沿用 Phase 1 的键和格式。

每个唯一文档记录一条 `hit`、`read_ms`、`prefill_ms` 和 `write_ms`
日志。请求融合另记 `spans`、`unique_docs`、`blend_ms` 和
`selected_tokens`。CUDA 用例 `test_multiple_documents` 记录请求端到端耗时、
完整 Prompt Prefill 对照和完整贪心输出，并注入异常和取消以检查加载器状态和
GPU 缓冲区释放。跨请求并发构建、请求引用和 LRU 属于后续阶段。

RTX 4090、vLLM 0.10.0 和 Mistral-7B-Instruct-v0.2 环境中，21 项
CPU 测试和 2 项 CUDA 测试通过。100% 重算时，8 个多文档场景的完整
贪心输出均与完整 Prefill 一致。15% 重算时，对同一条三文档 Prompt，
全冷、部分命中和全命中的输出相同，但在这个跨文档问题上把 Kyoto
答成了 Paris。按全冷、部分命中、全命中的顺序，单次端到端耗时为
327.16、296.65、260.21 ms，三个请求均选择 68 个 token 重算。
这些结果来自短样例，仍需用长文档和成组问答评估重算比例。
