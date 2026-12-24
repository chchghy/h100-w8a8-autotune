# Session Handoff

- **Updated**: 2026-12-24 23:16
- **Branch / Latest Commit**: `main` *(initial commit & private GitHub push in progress)*
- **Current Milestone**: Finalized **V6** model-guided autotune selector (`243/288 = 84.4%`, `≥0.99× 94.4%`, GM `1.0409×`), confirmed pure-selector saturation via 83-kernel H100 Oracle, and packaged a standalone portable bundle for Hygon BW1000 migration.

## Completed in Last Session
- Audited V4/V5 losses with an 83-kernel H100 Oracle probe (1,640 pairs), proving cold-GPU V18 kernel ceiling is `264/288 (91.7%)` and sustained ceiling is `~85%`.
- Upgraded selector to **V6 (`format_version = 4`)**: 3-regime (`small` & `prefill` bit-for-bit V5 + dedicated `mid` with SMEM occupancy features, leak-free `v18_dataset_336.csv`, Mid occupancy bucket, Pass-1 `tma_store=1`).
- Verified V6 on all **288 unseen LLM shapes** on `jiuding-h100` (`243/288 = 84.4%` win, `272/288 = 94.4%` ≥0.99×, GM `1.0409×`, 20/20 unit tests pass, MD5 synced locally & remotely). Logged as `EXP-008` in `docs/EXPERIMENTS.md`.
- Confirmed V6.1 (`M≥3072` Pass-1b `stages=5`, `EXP-009`) does not beat V6 win rate and reverted cleanly to V6.
- Packaged standalone 36 MB portable bundle outside this repo at `../v18-model-autotune-v6/` (45/45 tests pass) with a Hygon BW1000 DTK/HIP migration guide.

## Known Issues / Active Ceilings
- **Pure selector is saturated (~84.4%)**: `Decode` is 96/96 (100%), `Mid` has 100% of known Oracle winners in Top-4, and `M=6144` suffers 700W TDP clock throttling under sustained runs.
- **Unwinnable kernel gaps (24/288)**: 14 shapes at `M ∈ {24, 32, 96}` with deep K / narrow N lose to CUTLASS because `mygemm/v18` lacks a general Split-K WGMMA kernel.

## Exact Next Step (Choose Track A or Track B)
1. **Track A — Push H100 V18 > 90% (Kernel-Side)**: Implement a general Split-K WGMMA kernel in `mygemm/v18` for `M ∈ {24, 32, 96}`, `N ≤ 8192`, `K ≥ 13824` (expected `+12–14` wins → `~89–90%`), then re-collect `mid` training rows and retrain V6.
2. **Track B — Hygon BW1000 Migration**: Start from `../v18-model-autotune-v6/docs/MIGRATION_GUIDE.md`; port CUDA kernels/CMake/bridge to DTK `hipcc`, run original 288-shape `autotune.sh` to collect `bw1000_dataset_288.csv`, then adapt `model_selector.py` hardware constants & Layer 1/2 rules and retrain.

## Key Files to Touch Next
- Selector & tests: `v18-model-autotune/experiments/h100_w8a8/model_selector.py`, `test_model_selector.py`
- Latest V6 report: `results/V18_ModelAutotune_V6_Unseen288_vs_CUTLASS.xlsx`
- Design doc: `docs/H100_W8A8_GEMM_模型引导Autotune机制设计.md`
