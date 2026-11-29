# SPDX-License-Identifier: Apache-2.0
"""FlexAttention for document KV reuse with queries at arbitrary positions."""

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from lmcache.v1.compute.attention.metadata import LMCFlashAttnMetadata


_BLOCK_MASK_SIZE = 128
_compiled_flex_attention = torch.compile(flex_attention, dynamic=False)


def forward_selected_flex(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    positions: torch.Tensor,
    attn_metadata: LMCFlashAttnMetadata,
    scale: float,
    left_window: int,
) -> torch.Tensor:
    cache_key = (positions, key.size(0), left_window)
    block_mask = attn_metadata.selected_block_masks.get(cache_key)
    if block_mask is None:
        num_queries = positions.numel()
        # Mask construction can evaluate rows in the padded tail of the last block.
        padded_positions = torch.nn.functional.pad(
            positions, (0, (-num_queries) % _BLOCK_MASK_SIZE)
        )

        def allowed(batch, head, query_index, key_index):
            position = padded_positions[query_index]
            keep = (query_index < num_queries) & (key_index <= position)
            if left_window >= 0:
                keep = keep & (key_index >= position - left_window)
            return keep

        block_mask = create_block_mask(
            allowed,
            B=1,
            H=None,
            Q_LEN=num_queries,
            KV_LEN=key.size(0),
            device=str(query.device),
            BLOCK_SIZE=_BLOCK_MASK_SIZE,
            _compile=True,
        )
        attn_metadata.selected_block_masks[cache_key] = block_mask

    q, k, v = (tensor.transpose(0, 1).unsqueeze(0) for tensor in (query, key, value))
    result = _compiled_flex_attention(
        q,
        k,
        v,
        block_mask=block_mask,
        scale=scale,
        enable_gqa=q.size(1) != k.size(1),
        # These tiles fit the RTX 4090 and apply to the prefill kernel.
        kernel_options={
            "BLOCK_M": 32,
            "BLOCK_N": 32,
            "FORCE_USE_FLEX_ATTENTION": True,
        },
    )
    output.copy_(result.squeeze(0).transpose(0, 1))
    return output
