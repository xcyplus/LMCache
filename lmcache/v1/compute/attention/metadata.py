# SPDX-License-Identifier: Apache-2.0
# Standard
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

# Third Party
import torch

if TYPE_CHECKING:
    from torch.nn.attention.flex_attention import BlockMask


@dataclass
class LMCAttnMetadata:
    pass


@dataclass
class LMCFlashAttnMetadata(LMCAttnMetadata):
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_query_len: torch.Tensor
    max_seq_len: torch.Tensor
    selected_block_masks: dict[tuple[torch.Tensor, int, int], "BlockMask"] = field(
        default_factory=dict
    )
