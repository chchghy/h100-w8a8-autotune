# V13 small-M GEMV experiment

V13 keeps V12 intact and adds a standalone signed INT8 `__dp4a` path for `M=1..16`.
Each warp computes several output columns, accumulates INT8 dot products in INT32, then applies
the per-row/per-column FP32 scales and writes BF16. The candidate requires `K % 128 == 0`.

`experiments/h100_w8a8/bench_smallm.py` tunes the DP4A tile parameters and compares finalists
against the V12 per-shape best and the existing vLLM CUTLASS scaled INT8 operator. It reuses the
same inputs and cache-flush benchmark helper, and checks sampled results against an FP64 reference.

The H100 runner uses the existing V12 result and CUTLASS wheel on `jiuding-h100`; it does not
modify either baseline. Build and run it with:

```bash
bash experiments/h100_w8a8/run_smallm_h100.sh
```
