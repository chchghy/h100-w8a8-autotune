# Project Context & Rules (`h100-w8a8-autotune` / `mygemm_h100_ab`)

## 1. Objective & Baseline
- **Goal**: Build, evaluate, and iterate on an H100 SM90a W8A8 (INT8×INT8→BF16) GEMM kernel suite (`mygemm/v18`) and its three-layer **model-guided autotune selector** (`v18-model-autotune`, currently **V6**), maximizing unseen-shape win rate and Geomean speedup over vLLM CUTLASS while keeping end-to-end tuning time under ~6 minutes for 288 shapes.
- **Baseline / Reference**:
  - **External Baseline**: vLLM CUTLASS W8A8 (`_C_stable_libtorch.abi3.so`), paired round-by-round (`10 rounds × 20 iterations`) on H100.
  - **Current Champion (V6)**: `243 / 288 (84.4%)` Few-Shot Top-4 win rate, `272 / 288 (94.4%)` ≥ 0.99×, Geomean `1.0409×` (`0.9273× ~ 1.2176×`), Decode `96/96 (100.0%)`, Mid `71/96 (74.0%)`, Prefill `76/96 (79.2%)` on `unseen_288_llm_shapes.txt`.

## 2. Environment & Toolchain
- **Target Hardware (Remote)**: NVIDIA H100 80GB HBM3 (`sm_90a`, 132 SMs, 1979 INT8 TOPS, 3350 GB/s HBM3, 227 KB opt-in SMEM/SM, 50 MB L2).
- **Local Dev Environment (Mac)**:
  - Python (training, CV, unit tests, Excel generation): `/Users/ghy/anaconda3/bin/python3` (has `numpy`, `scikit-learn`, `openpyxl`).
- **Remote Execution Server**:
  - SSH Host Alias: `jiuding-h100` *(configured in `~/.ssh/config`; never store keys or tokens in repo)*
  - Remote Project Root: `/home/gehongyu/mygemm_h100_ab`
  - Remote Autotune Dir: `/home/gehongyu/mygemm_h100_ab/mygemm/v18-model-autotune`
  - Remote Python: `/flagos/bin/python3` (`numpy 1.26.4`, **no `scikit-learn`**)
  - Remote Build Env:
    - `PATH=/home/gehongyu/mygemm_h100_ab/tools/cuda/bin:$PATH`
    - `NVCC=/home/gehongyu/mygemm_h100_ab/tools/cuda/bin/nvcc` (CUDA 13.3)
    - `MYGEMM_CUTLASS_ROOT=/home/gehongyu/mygemm_h100_ab/tools/cutlass-4.4.2`
    - `VLLM_OP=/home/gehongyu/mygemm_h100_ab/cutlass_w8a8/.vllm-wheel/vllm/_C_stable_libtorch.abi3.so`

## 3. Standard Commands
- **Unit Tests (Local, 20 tests, ~6s)**:
  ```bash
  cd v18-model-autotune && /Users/ghy/anaconda3/bin/python3 -m unittest discover -s experiments/h100_w8a8 -p 'test_*.py' -v
  ```
- **Retrain V6 Models (Local, ~50s)**:
  ```bash
  cd v18-model-autotune && /Users/ghy/anaconda3/bin/python3 experiments/h100_w8a8/model_selector.py train --data data/v18_dataset_336.csv --out-dir models
  ```
- **Dry-Run Selection (Local or Remote)**:
  ```bash
  python3 experiments/h100_w8a8/model_autotune.py --shape 512 7168 7168 --top-k 4 --dry-run
  ```
- **Sync Selector & Models to `jiuding-h100`**:
  ```bash
  scp v18-model-autotune/experiments/h100_w8a8/{model_selector.py,test_model_selector.py} jiuding-h100:/home/gehongyu/mygemm_h100_ab/mygemm/v18-model-autotune/experiments/h100_w8a8/
  scp v18-model-autotune/models/v18_selector_{general,thermal}.json jiuding-h100:/home/gehongyu/mygemm_h100_ab/mygemm/v18-model-autotune/models/
  ```
- **Full 288 Unseen LLM Shapes Benchmark (Remote H100, ~6 min)**:
  ```bash
  ssh -o ServerAliveInterval=20 jiuding-h100 "cd /home/gehongyu/mygemm_h100_ab/mygemm/v18-model-autotune && \
    PATH=/home/gehongyu/mygemm_h100_ab/tools/cuda/bin:\$PATH NVCC=/home/gehongyu/mygemm_h100_ab/tools/cuda/bin/nvcc \
    MYGEMM_CUTLASS_ROOT=/home/gehongyu/mygemm_h100_ab/tools/cutlass-4.4.2 \
    /flagos/bin/python3 experiments/h100_w8a8/model_autotune.py \
      --shapes-file data/unseen_288_llm_shapes.txt --top-k 4 --rounds 10 --iterations 20 \
      --vllm-op /home/gehongyu/mygemm_h100_ab/cutlass_w8a8/.vllm-wheel/vllm/_C_stable_libtorch.abi3.so \
      --output-dir results/unseen-288shapes-<tag>"
  ```

## 4. Repository Map
- `v18-model-autotune/`: Model-guided autotune selector code, training/eval data, and pure-NumPy JSON models
  - `experiments/h100_w8a8/model_selector.py`: Three-layer selector (Layer 1 pruning, Layer 2 hardware features, Layer 3 multi-regime 3-seed bagged GBDT + diversified `select_topk`)
  - `experiments/h100_w8a8/model_autotune.py`: Candidate generation, Top-K selection, CMake build & H100 benchmark driver
  - `experiments/h100_w8a8/test_model_selector.py`: Contract, parity, schema, and sklearn-blocked inference unit tests
  - `data/`: `v18_dataset_288.csv`, `v18_dataset_336.csv` (leak-free), `unseen_60_llm_shapes.txt`, `unseen_288_llm_shapes.txt`
  - `models/`: `v18_selector_general.json`, `v18_selector_thermal.json` (`format_version = 4`, pure-NumPy inference)
- `docs/`: Architecture & design reports, `EXPERIMENTS.md` (ledger + dead-ends), `HANDOFF.md` (live state)
- `results/`: Historical & latest Excel benchmark reports (`V17..V18`, `Unseen30/60/288 V1–V6`) and paired CSV summaries

## 5. Project Hard Constraints & Red Lines
1. **Pure-NumPy Inference**: `model_selector.py` top-level imports MUST stay strictly stdlib + `numpy` (no `sklearn`/`pandas` at top level; H100 server has no `sklearn`). `sklearn` vs `predict_numpy` max abs error must remain `< 1e-5` (currently `~2.66e-15`).
2. **Zero Data Leakage**: Training sets (`v18_dataset_288.csv`, `v18_dataset_336.csv`) MUST maintain **0% `(N, K)` overlap** with `unseen_60_llm_shapes.txt` and `unseen_288_llm_shapes.txt`.
3. **Scope Isolation**: Do not modify `mygemm/v18` CUDA kernels, `latest_tuning.py`, `bench_full_ab.py`, or `bench_cutlass_int8.py` during pure selector iterations; never overwrite historical `results/` or Excel reports.
4. **Paired Fair Benchmarking**: All reported speedups vs vLLM CUTLASS must come from paired `--rounds 10 --iterations 20` runs on H100 with no silent fallback.
5. **Local-Edit + Remote-Run Hygiene**: Local repo is the single source of truth; sync to `jiuding-h100` and verify MD5 parity after every milestone. Never commit credentials, build artifacts, `.log` files, or heavy `candidates.csv` sweeps.
