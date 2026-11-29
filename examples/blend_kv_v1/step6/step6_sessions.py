# SPDX-License-Identifier: Apache-2.0
"""Run capacity pilots using the same settings for all Step 6 baselines."""

import os
from pathlib import Path
import sys

from step6_sweep_support import replace_once


path = Path(os.environ["STEP6_REPO"]) / "examples/blend_kv_v1/session_benchmark.py"
sys.path.insert(0, str(path.parent))
source = path.read_text()
source = replace_once(source, "    counts = [2 + i % 4 for i in range(size)]", "    counts = [3] * size")
if os.environ.get("STEP6_HOTPOT"):
    source = replace_once(source, '                layout = trace(count, rate, distribution, args.seed + repeat)\n                workload = list(encode_requests(llm.get_tokenizer(), layout, args.doc_tokens))', '''                from step6_session_workload import make_workload
                layout, workload = make_workload(
                    llm.get_tokenizer(), os.environ['STEP6_HOTPOT'], count, rate,
                    args.seed + repeat,
                )''')
    source = replace_once(source, 'workload[: min(4, len(workload) // 4)]', 'workload[:1]')
source = replace_once(source, '    import torch\n    from vllm import LLM, SamplingParams', '''    import torch
    from step6_gpu import board_memory_used
    torch._dynamo.config.recompile_limit = 512
    torch._dynamo.config.accumulated_recompile_limit = 4096
    from vllm import LLM, SamplingParams''')
source = replace_once(source, 'temperature=0, max_tokens=max_tokens, stop=["\\n", "."],',
                     'temperature=0, max_tokens=max_tokens, ignore_eos=True,')
source = replace_once(source, 'max_num_batched_tokens=8192, max_num_seqs=16',
                     'max_num_batched_tokens=16384, max_num_seqs=8')
source = replace_once(source, 'gpu_memory_utilization=0.8,', 'gpu_memory_utilization=0.65,')
source = replace_once(source, '                    torch.cuda.reset_peak_memory_stats()', '''                    initial_allocated = torch.cuda.memory_allocated()
                    initial_reserved = torch.cuda.memory_reserved()
                    gpu_total = torch.cuda.get_device_properties(0).total_memory
                    board_initial = board_memory_used()
                    torch.cuda.reset_peak_memory_stats()''')
source = replace_once(source, '                        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),', '''                        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        cuda_initial_allocated_bytes=initial_allocated,
                        cuda_initial_reserved_bytes=initial_reserved,
                        gpu_total_bytes=gpu_total, gpu_initial_used_bytes=board_initial,
                        gpu_peak_occupancy_pct=(max(sample[2] for sample in samples) * 2**20 / gpu_total * 100) if samples else None,
                        commit=os.environ['STEP6_COMMIT'],
                        workload_kind='hotpot_repeated_requests' if os.environ.get('STEP6_HOTPOT') else 'synthetic_capacity_pilot',
                        configured_cpu_kv_gib=args.cpu_gb if args.strategy != 'full' else 0,
                        finished_128_tokens=sum(len(r['tokens']) == 128 for r in rows),''')
source = replace_once(source, '        row["em"] = exact_match(row["text"], row["gold"])\n        row["f1"] = f1_score(row["text"], row["gold"])', '''        words = row['text'].strip().split()
        lines = row['text'].strip().splitlines()
        row['answer'] = (lines[0] if lines else '') if os.environ.get('STEP6_HOTPOT') else (words[0] if words else '')
        row['em'] = exact_match(row['answer'], row['gold'])
        row['f1'] = f1_score(row['answer'], row['gold'])''')

exec(compile(source, str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
