# DocCache Step 6 experiments

The [experiment checklist](DocCache_End_to_End_Performance_Experiment_Checklist.md)
defines the workload and reporting rules. Run from Linux with the model, vLLM,
PyTorch and the LMCache CUDA extension installed. The benchmark drivers reuse the
Phase 3 sweep and multi-session scripts from this checkout.

Set `STEP6_HOTPOT` to the HotpotQA distractor validation JSON, `STEP6_MODEL` to the
local model, `STEP6_SSD` to a dedicated cache directory, and `STEP6_OUTPUT` to a
results directory. Optionally set `STEP6_PYTHON` to the benchmark virtual
environment's Python executable. Use a fresh output directory for each run.

```bash
bash examples/blend_kv_v1/step6/run.sh A1
bash examples/blend_kv_v1/step6/run.sh A2 doccache
python examples/blend_kv_v1/step6/step6_report.py "$STEP6_OUTPUT" "$STEP6_OUTPUT/summary"
```

Run E, A1, D and F once each, and run A2 and A3 once per method on the same GPU
in sequence. Preserve the JSONL, configurations and exit codes when using a
background runner. A1's integrated sweep measures Full Prefill and DocCache.
