#!/usr/bin/env python3
"""Build and benchmark original versus raster persistent kernels on selected shapes."""
import argparse,contextlib,csv,io,os,shutil,subprocess,sys
from pathlib import Path
from latest_tuning import Config,HERE,WARP_ROOT,build_stage

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--rounds',type=int,default=5);p.add_argument('--iterations',type=int,default=20);args=p.parse_args()
 work=args.output.resolve();work.mkdir(parents=True,exist_ok=False)
 nvcc=shutil.which(os.environ.get('NVCC','nvcc'));cutlass=os.environ.get('MYGEMM_CUTLASS_ROOT')
 if not nvcc or not cutlass: raise ValueError('set NVCC and MYGEMM_CUTLASS_ROOT')
 for name in ('latest_generated_candidates.inc','latest_generated_warp.inc'): (work/name).touch()
 buf=io.StringIO()
 from latest_tuning import warp_toolkit
 with contextlib.redirect_stdout(buf): warp_toolkit.gen_reduce_func()
 (work/'warp_templates.data').write_text(buf.getvalue())
 subprocess.run([sys.executable,str(WARP_ROOT/'scripts/toolkit.py'),'split','--lines-per-file=4','--template-file',str(work/'warp_templates.data'),'--code-gen-dir',str(work/'warp_code_gen')],check=True)
 lib=work/'cmake/libmygemm_latest.so'
 subprocess.run(['cmake','-S',str(HERE),'-B',str(lib.parent),f'-DCMAKE_CUDA_COMPILER={nvcc}','-DMYGEMM_LATEST_ONLY=ON',f'-DMYGEMM_WARP_CODE_GEN_DIR={work / "warp_code_gen"}','-DMYGEMM_NATIVE_SM90=pingpong_scale',f'-DMYGEMM_CUTLASS_ROOT={Path(cutlass).resolve()}',f'-DMYGEMM_GENERATED_TUNE_DIR={work}'],check=True)
 configs=[Config(128,128,stages=6,tma_store=1,persistent=i) for i in (1,2,3,4)]
 shapes=[(1024,6144,4096),(2048,2560,5120),(1024,5120,2048),(8192,2560,5120),(8192,25600,5120)]
 build_stage({shape:configs for shape in shapes},'ab',lib,work)
 subprocess.run([sys.executable,'-u',str(HERE/'bench_full_ab.py'),'--library',str(lib),'--candidate-plan',str(work/'ab.json'),'--output',str(work/'ab.csv'),'--rounds',str(args.rounds),'--iterations',str(args.iterations)],check=True)
 print(f'completed: {work / "ab.csv"}',flush=True)
if __name__=='__main__':main()
