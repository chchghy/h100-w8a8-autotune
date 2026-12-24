#!/usr/bin/env python3
import contextlib, csv, io, json, subprocess, sys
from pathlib import Path

res_dir = Path(sys.argv[1])
v18_dir = Path('/home/gehongyu/mygemm_h100_ab/mygemm/v18')
sys.path.insert(0, str(v18_dir / 'experiments/h100_w8a8'))
import latest_tuning as lt

v17_best = Path('/home/gehongyu/mygemm_h100_ab/mygemm/v17/results/v23-full288-20261213-105452/best_config.csv')
recheck_best = Path('/home/gehongyu/mygemm_h100_ab/mygemm/v18/results/recheck-8192x24576x4096/best_config.csv')
v18_95_best = res_dir / 'best_config.csv'

by_shape = {}
fieldnames = None
# 1. Reuse 192 M<=16 winners from V17 (192/192 = 100% winning, identical kernel code)
with v17_best.open(newline='') as f:
    r = csv.DictReader(f)
    fieldnames = r.fieldnames
    for row in r:
        if int(row['M']) <= 16:
            by_shape[(int(row['M']), int(row['N']), int(row['K']))] = dict(row)

# 2. Reuse 8192x24576x4096 winner from V18 recheck
with recheck_best.open(newline='') as f:
    for row in csv.DictReader(f):
        by_shape[(int(row['M']), int(row['N']), int(row['K']))] = dict(row)

# 3. Load 95 newly tuned M>=32 winners from V18
with v18_95_best.open(newline='') as f:
    for row in csv.DictReader(f):
        by_shape[(int(row['M']), int(row['N']), int(row['K']))] = dict(row)

assert len(by_shape) == 288, f'Expected 288 shapes, got {len(by_shape)}'
print('[merge] Merged 288 winners (192 M<=16 reused + 1 recheck + 95 newly tuned V18).', flush=True)

unified_work = res_dir / 'final_codegen_288'
unified_work.mkdir(parents=True, exist_ok=True)
(unified_work / 'latest_generated_candidates.inc').touch()
(unified_work / 'latest_generated_warp.inc').touch()

templates = io.StringIO()
with contextlib.redirect_stdout(templates):
    lt.warp_toolkit.gen_reduce_func()
(unified_work / 'warp_templates.data').write_text(templates.getvalue())
subprocess.run([sys.executable, str(lt.WARP_ROOT / 'scripts/toolkit.py'), 'split', '--lines-per-file=4',
                '--template-file', str(unified_work / 'warp_templates.data'),
                '--code-gen-dir', str(unified_work / 'warp_code_gen')], check=True)

nvcc = '/home/gehongyu/mygemm_h100_ab/tools/cuda/bin/nvcc'
cutlass = '/home/gehongyu/mygemm_h100_ab/tools/cutlass-4.4.2'
unified_library = unified_work / 'cmake/libmygemm_latest.so'
subprocess.run(['cmake', '-S', str(v18_dir / 'experiments/h100_w8a8'), '-B', str(unified_library.parent),
                f'-DCMAKE_CUDA_COMPILER={nvcc}', '-DMYGEMM_LATEST_ONLY=ON',
                f'-DMYGEMM_WARP_CODE_GEN_DIR={unified_work / "warp_code_gen"}',
                '-DMYGEMM_NATIVE_SM90=pingpong_scale', f'-DMYGEMM_CUTLASS_ROOT={cutlass}',
                '-DMYGEMM_PINGPONG_GRID_STRIDE=ON', '-DMYGEMM_PINGPONG_FULL_M_FASTPATH=ON',
                '-DMYGEMM_PINGPONG_CLUSTER_FULL_B_MULTICAST=ON',
                '-DMYGEMM_PINGPONG_MMA_PROLOGUE=ON', '-DMYGEMM_PINGPONG_SCALE_REGS=ON',
                '-DMYGEMM_PINGPONG_DIRECT_STAGE=ON', '-DMYGEMM_PINGPONG_TRYWAIT=ON',
                '-DMYGEMM_PINGPONG_STMATRIX=ON', '-DMYGEMM_WGMMA_WAIT_FENCE=ON',
                '-DMYGEMM_PINGPONG_CONSUMER_GROUPS=2', f'-DMYGEMM_GENERATED_TUNE_DIR={unified_work}'], check=True)

winners_plan = {}
rows_out = []
for shape in sorted(by_shape.keys(), key=lambda x: (x[1], x[2], x[0])):
    row = by_shape[shape]
    cfg = json.loads(row['parameters'])
    config = (lt.WarpConfig(**cfg) if row['family'] == 'warp_mma' else
              lt.SmallMTransposeConfig(**cfg) if row['family'] == 'smallm_transpose' else
              lt.SplitK2Config(**cfg) if row['family'] == 'wgmma_splitk' else
              lt.UnifiedConfig(**cfg) if row['family'] == 'wgmma_fixed' else lt.Config(**cfg))
    assert config.mode == int(row['mode']), f'mode mismatch for {shape}'
    winners_plan[shape] = [config]
    row['library'] = str(unified_library.relative_to(res_dir))
    rows_out.append(row)

lt.build_stage(winners_plan, 'winners', unified_library, unified_work, consumer_groups=2)

with (res_dir / 'best_config_288.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(rows_out)

print('[merge] Unified 288-shape library built successfully:', unified_library, flush=True)
