#!/usr/bin/env python3
"""Verify the V18 M=128 Cluster2 TMA path against exact INT32 dot products."""

import argparse
import ctypes as ct
from pathlib import Path


SHAPES = ((128, 5120, 4096), (128, 5120, 5120), (128, 5120, 6400),
          (128, 5120, 12800), (128, 24576, 4096))
MODE = 30_000_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        parser.error("select an H100 using CUDA_VISIBLE_DEVICES")

    lib = ct.CDLL(str(args.library.resolve()))
    lib.mygemm_full_get_info.argtypes = [ct.c_int] * 4 + [ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t)]
    lib.mygemm_full_get_info.restype = ct.c_int
    lib.mygemm_full_run.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 7
    lib.mygemm_full_run.restype = ct.c_int
    last_error = getattr(lib, "mygemm_latest_last_error", None) or lib.mygemm_fixed_best_last_error
    last_error.restype = ct.c_char_p

    device = torch.device("cuda")
    stream = torch.cuda.Stream(device=device)
    torch.manual_seed(2026)
    with torch.inference_mode(), torch.cuda.stream(stream):
        for m, n, k in SHAPES:
            a = torch.randint(-128, 128, (m, k), dtype=torch.int8, device=device)
            b = torch.randint(-128, 128, (n, k), dtype=torch.int8, device=device)
            sfa = torch.rand(m, dtype=torch.float32, device=device).mul_(0.009).add_(0.001)
            sfb = torch.rand(n, dtype=torch.float32, device=device).mul_(0.009).add_(0.001)
            output = torch.full((m + 1, n), float("nan"), dtype=torch.bfloat16, device=device)
            config = ct.create_string_buffer(256)
            workspace_bytes = ct.c_size_t()
            status = lib.mygemm_full_get_info(MODE, m, n, k, config, len(config), ct.byref(workspace_bytes))
            if status:
                raise RuntimeError(last_error().decode())
            workspace = torch.empty(max(128, workspace_bytes.value), dtype=torch.uint8, device=device)
            pointers = (workspace.data_ptr(), a.data_ptr(), sfa.data_ptr(), b.data_ptr(),
                        sfb.data_ptr(), output[:m].data_ptr(), stream.cuda_stream)
            status = lib.mygemm_full_run(MODE, m, n, k, *map(ct.c_void_p, pointers))
            if status:
                raise RuntimeError(last_error().decode())

            b_t = b.t().contiguous()
            if hasattr(torch, "_int_mm"):
                accum = torch._int_mm(a, b_t)
            else:
                accum = (a.double() @ b_t.double()).to(torch.int32)
            reference = ((accum.float() * sfa[:, None]) * sfb[None, :]).to(torch.bfloat16)
            torch.cuda.synchronize(device)
            torch.testing.assert_close(output[:m], reference, rtol=0, atol=0)
            assert torch.isnan(output[m]).all().item(), f"M={m}, N={n}, K={k}: output guard was overwritten"
            print(f"M={m} N={n} K={k} {config.value.decode()} exact BF16 and guard verified", flush=True)
            del a, b, b_t, sfa, sfb, output, workspace, accum, reference
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
