# Experiment & Iteration Ledger

> Append-only ledger of `v18-model-autotune` iterations, H100 paired A/B benchmarks vs vLLM CUTLASS, and confirmed dead-ends.

## Thematic Docs Index (`docs/`)
- [H100_W8A8_GEMM_模型引导Autotune机制设计.md](./H100_W8A8_GEMM_模型引导Autotune机制设计.md) — Complete 3-layer selector design, V1→V6 evolution & 288-shape H100 results
- [H100_W8A8_GEMM_Kernel优化路线总结.md](./H100_W8A8_GEMM_Kernel优化路线总结.md) — V1→V18 CUDA kernel optimization roadmap
- [H100_W8A8_GEMM优化演进报告.md](./H100_W8A8_GEMM优化演进报告.md) — Detailed kernel evolution report
- [优化演进与CUTLASS对照.md](./优化演进与CUTLASS对照.md) — Kernel vs CUTLASS comparison

---

## Experiment Table

| ID | Date | Version / Scope | Eval Set | Core Change | Verification | Key Metrics (Few-Shot Top-4 vs vLLM CUTLASS) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| EXP-001 | 2026-12-16 | V1 Baseline | Unseen-30 | 3-layer selector (`format_v2`, 56 features, `margin=0.08`, 2-regime `small/large`) | PASS | Win `22/30 (73.3%)`, ≥0.99× `80.0%`, GM `1.0352×`, Min `0.9536×` | Baseline |
| EXP-002 | 2026-12-17 | V2 | Unseen-60 | Expanded eval to 60 unseen LLM shapes; fixed analytical feature tests; refined Layer 1 `Mid` & `Prefill` gates | PASS (18 tests) | Win `47/60 (78.3%)`, ≥0.99× `88.3%`, GM `1.0359×`, Min `0.9239×` (2m51s) | Keep |
| EXP-003 | 2026-12-17 | V3.1 | Unseen-60 | Added Pass 1a `cluster_m` coverage at `M≥1024`, `output_stages=2` Pass-1 skip, clone suppression | PASS (18 tests) | Win `48/60 (80.0%)` (orig30 `80%`, new30 `80%`), ≥0.99× `88.3%`, GM `1.0373×`, Min `0.9463×` (2m38s) | Keep |
| EXP-004 | 2026-12-18 | V4 | Unseen-288 | Pruned 6 redundant features (`56→50`, `format_v3`), `NARROW_TILES128_LIMIT=int(1.5*132)=198`, unified `MARGIN_GUARD=0.06`; expanded benchmark to **288 balanced unseen LLM shapes** (16 NKs × 18 Ms) | PASS (18 tests) | Top-1: `76.0%`, GM `1.0265×` \| **Top-4: `235/288 (81.6%)`, ≥0.99× `91.3%`, ≥0.98× `95.1%`, GM `1.0384×`, Min `0.9343×`** (5m30s) | Keep (New 288 Baseline) |
| EXP-005 | 2026-12-20 | V5 | Unseen-288 | 3-seed bagged GBDT (`seeds=(42,137,2026)`, `mf=0.85`, `1/rel³`, folded to single flat tree list), Pass-1 `stages=6` preference (`M≥512, K≥768`), Pass 1a extended to `M≥512` with `MID_PREFILL_MARGIN_GUARD=0.12` | PASS (20 tests, parity `2.66e-15`) | Top-1: `76.4%`, GM `1.0295×` \| **Top-4: `242/288 (84.0%)` (+7), ≥0.99× `92.4%`, ≥0.98× `95.8%`, GM `1.0400×`, Min `0.9079×`**; Prefill `69→78/96 (81.2%)` (6m04s) | Keep |
| EXP-006 | 2026-12-20 | H100 Oracle Probe | 46 V5 Losses | Probed 83 unique V18 kernels (1,640 pairs) across all 46 V5 losing shapes on H100 | PASS | **22/46 flippable → Cold-GPU Oracle ceiling = `264/288 (91.7%)`**; 24/288 strictly unwinnable (14 deep-K narrow-N missing general Split-K); uncovered 2-CTA/SM `7189` (`+12.7%` at `96×18432×7168`, `+5.9%` at `128×18432×7168`) | Diagnostic Milestone |
| EXP-007 | 2026-12-20 | V6-draft & V7-4regime | Unseen-288 | Leak-free +48 gap-fill training shapes (`v18_dataset_336.csv`, `M∈{24,96,256,512}` on original 12 training NKs, 0% overlap); tested 3-regime & 4-regime with `smem_ctas_per_sm`/`occ_waves` across all regimes | PASS (20 tests) | V6-draft: `238/288 (82.6%)`, GM `1.0413×`; V7-4regime: `238/288 (82.6%)`, GM `1.0410×` (`Mid` +2 wins, `Prefill` diluted by 5-round `M=256/512`) | Reverted (Replaced by EXP-008) |
| EXP-008 | 2026-12-21 | **V6 (Final Champion)** | Unseen-288 | `format_v4` 3-regime (`small≤16`, `mid 17..128`, `prefill>128`): `small` & `prefill` kept **100% bit-for-bit V5** (50/51 features, pure 288 dataset); dedicated `mid` uses `v18_dataset_336.csv` + SMEM occupancy features (`52/53`) + Mid occupancy bucket `(fam,tm,tn,tk,st≤3)` + Pass-1 `tma_store=1` (`tn≥64`) | PASS (20 tests, parity `2.66e-15`, MD5 synced) | Top-1: ≥0.99× `86.1%`, ≥0.98× `90.6%`, GM `1.0299×` \| **Top-4: `243/288 (84.4%)` (+1), ≥0.99× `272/288 (94.4%)` (+6, record), GM `1.0409×`, Min `0.9273×`, Max `1.2176×`**; Decode `96/96`, Mid `71/96 (+3)` (6m06s) | **Current Champion** |
| EXP-009 | 2026-12-21 | V6.1 Ablation | Unseen-288 | Allowed `stages=5` in Pass 1b for `M≥3072` (replacing `8009138` linear slot #4) | PASS (20 tests) | Top-4: `239/288 (83.0%)`, ≥0.99× `92.7%`, GM `1.0406×` (`M=3072/6144` GM `+0.26%`, but overall win rate within H100 `±2~4` jitter, did not beat V6) | Reverted (Selector Saturated) |

---

## Confirmed Dead-Ends & Pitfalls (Do Not Repeat)

- **[2026-12-17 | V3 Feature Engineering]**: Adding 4 extra cluster/raster interaction features → degraded 12-fold NK CV Top-1 regret (`1.449% → 1.499%`) → **Decision**: Abandoned; feature pruning (`56 → 50`) won decisively instead.
- **[2026-12-20 | V6-draft / V7 Prefill Training]**: Mixing 5-round gap-fill `M=256/512` rows into `prefill` OR splitting `transition (256..512)` into a tiny 24-shape 4th regime → diluted `M=1024` or starved `M=256/512` (`242 → 238/288`) → **Decision**: Keep `prefill` on pure `v18_dataset_288.csv` (`M≥32`) and only use gap-fill `M∈{24,96}` for dedicated `mid`.
- **[2026-12-20 | Clean V6 Draft]**: Adding `smem_ctas_per_sm`/`occ_waves` to `prefill` AND restricting Pass 1a to `is_persistent==1` at `M=512..1024` → perturbed `(1024, 3584, 18944)` (`-11.7%`) and kicked out winning non-persistent `9145`/`8917` on `(512, 3584, 18944)` and `(1024, 3584, 3584)` → **Decision**: Confined occupancy features strictly to `mid` and kept V5 Pass-1a untouched.
- **[2026-12-21 | V6.1 `M≥3072` Pass-1b `stages=5`]**: Opening `stages=5` in Pass 1b at `M≥3072` raised `M=3072/6144` Geomean by `+0.25%` but failed to surpass V6's `243/288 (84.4%)` win rate due to H100 sustained 700W TDP jitter → **Decision**: Reverted to V6.
- **[2026-12-20 | 90% Pure-Selector Goal]**: 83-kernel H100 Oracle proved `24/288` shapes cannot beat CUTLASS under any existing V18 kernel (cold ceiling `264/288 = 91.7%`; sustained-run ceiling `~85%` after `M=6144` TDP throttling). Breaking 90% requires **CUDA kernel work** in `mygemm/v18` (general Split-K WGMMA for `M=24..96` deep-K narrow-N unlocks ~12–14 shapes).
