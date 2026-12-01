"""Independent document prefill with optional immutable prefix K/V."""

import torch

from lmcache.v1.compute.attention.metadata import LMCFlashAttnMetadata


@torch.inference_mode()
def prefill(model, suffix_ids, prefix=None, *, device='cuda', first_layer_done=None):
    """Return new CPU KV and final-token logits; prefix is per-layer [2, P, H]."""
    if not suffix_ids:
        raise ValueError('An empty suffix is a metadata-only operation')
    depth = model.num_layers
    cached = prefix[0].shape[1] if prefix is not None else 0
    if prefix is not None and (len(prefix) != depth or not cached or any(
            kv.ndim != 3 or tuple(kv.shape[:2]) != (2, cached) for kv in prefix)):
        raise ValueError('Invalid independent document prefix shape')
    length = len(suffix_ids)
    total = cached + length
    native = model.vllm_model
    hidden = native.get_input_embeddings(torch.tensor(suffix_ids, dtype=torch.long, device=device))
    positions = torch.arange(cached, total, dtype=torch.long, device=device)
    q_offsets = torch.tensor([0, length], dtype=torch.int32, device=device)
    k_offsets = torch.tensor([0, total], dtype=torch.int32, device=device)
    metadata = LMCFlashAttnMetadata(q_offsets, k_offsets[1:], k_offsets, length, total)
    output = []
    residual = None
    for index, layer in enumerate(native.model.layers):
        if residual is None:
            residual = hidden
            normalized = layer.input_layernorm(hidden)
        else:
            normalized, residual = layer.input_layernorm(hidden, residual)
        attention = layer.self_attn
        qkv, _ = attention.qkv_proj(normalized)
        q, k, v = qkv.split((attention.q_size, attention.kv_size, attention.kv_size), dim=-1)
        q, k = attention.rotary_emb(positions, q, k)
        kv = torch.stack((k, v))
        if prefix is not None:
            previous = prefix[index]
            if previous.shape[2] != kv.shape[2] or previous.dtype != kv.dtype:
                raise ValueError('Prefix KV layout or dtype is incompatible')
            joined = torch.cat((previous.to(device, non_blocking=True), kv), dim=1)
        else:
            joined = kv
        heads = model.vllm_attn_layers[index]
        q = q.view(-1, heads.num_heads, heads.head_size)
        k = joined[0].view(-1, heads.num_kv_heads, heads.head_size)
        v = joined[1].view_as(k)
        result = model.lmc_attn_layers[index].forward_contiguous(q, k, v, torch.empty_like(q), metadata)
        hidden, _ = attention.o_proj(result.flatten(1))
        hidden, residual = layer.post_attention_layernorm(hidden, residual)
        hidden = layer.mlp(hidden)
        output.append(kv.cpu())
        if index == 0 and first_layer_done is not None:
            first_layer_done()
    hidden, _ = native.model.norm(hidden[-1:].contiguous(), residual[-1:].contiguous())
    logits = native.compute_logits(hidden, None)
    return output, logits.float().cpu().flatten()
