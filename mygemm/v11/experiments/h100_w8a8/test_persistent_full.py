#!/usr/bin/env python3
"""Full-output validation of persistent scheduling candidates on bounded shapes."""
import argparse,ctypes as C

def main():
 import torch
 p=argparse.ArgumentParser();p.add_argument('--library',required=True);args=p.parse_args()
 lib=C.CDLL(args.library);lib.mygemm_full_get_info.argtypes=[C.c_int]*4+[C.c_void_p,C.c_size_t,C.POINTER(C.c_size_t)];lib.mygemm_full_get_info.restype=C.c_int
 lib.mygemm_full_run.argtypes=[C.c_int]*4+[C.c_void_p]*7;lib.mygemm_full_run.restype=C.c_int;lib.mygemm_latest_last_error.restype=C.c_char_p
 torch.manual_seed(2026);device='cuda'
 for m,n,k in [(256,512,1024),(385,512,1024),(512,256,2048)]:
  a=torch.randint(-128,128,(m,k),device=device,dtype=torch.int8);b=torch.randint(-128,128,(n,k),device=device,dtype=torch.int8)
  sa=torch.rand(m,device=device,dtype=torch.float32)*0.01;sb=torch.rand(n,device=device,dtype=torch.float32)*0.01
  ref=((torch._int_mm(a,b.T).float()*sa[:,None])*sb[None,:]).bfloat16()
  for mode in (1523,11523,21523,31523):
   buf=C.create_string_buffer(256);size=C.c_size_t();rc=lib.mygemm_full_get_info(mode,m,n,k,buf,len(buf),C.byref(size))
   if rc: raise RuntimeError(lib.mygemm_latest_last_error().decode())
   ws=torch.empty(max(128,size.value),device=device,dtype=torch.uint8);out=torch.empty((m,n),device=device,dtype=torch.bfloat16)
   ptr=(ws.data_ptr(),a.data_ptr(),sa.data_ptr(),b.data_ptr(),sb.data_ptr(),out.data_ptr(),torch.cuda.current_stream().cuda_stream)
   if lib.mygemm_full_run(mode,m,n,k,*map(C.c_void_p,ptr)):raise RuntimeError(lib.mygemm_latest_last_error().decode())
   torch.cuda.synchronize();torch.testing.assert_close(out,ref,rtol=0.01,atol=0.001)
   print(f'PASS shape={(m,n,k)} mode={mode} elements={m*n}',flush=True)
if __name__=='__main__':main()
