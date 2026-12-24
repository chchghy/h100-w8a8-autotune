#!/usr/bin/env python3
"""Verify fused native SM90 output, including M tails and full-range signed INT8."""

import argparse
from pathlib import Path

from bench_mygemm import K, N, dispatch, info, load_library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    args = parser.parse_args()

    import torch

    torch.manual_seed(2026)
    device = torch.device("cuda")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        parser.error("select an H100 using CUDA_VISIBLE_DEVICES")
    library = load_library(args.library.resolve())
    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        for m in (1, 7, 8, 9, 16, 32, 63, 64, 65, 127, 128, 129, 257, 4095, 4096, 4097, 4225):
            a = torch.randint(-128, 128, (m, K), dtype=torch.int8, device=device)
            b = torch.randint(-128, 128, (N, K), dtype=torch.int8, device=device)
            if m == 127:
                a.fill_(-128)
                b[::2].fill_(-128)
                b[1::2].fill_(127)
            a_scale = torch.rand(m, dtype=torch.float32, device=device)
            b_scale = torch.rand(N, dtype=torch.float32, device=device)
            if m > 1:
                a_scale[-1] = 0
            b_scale[-1] = 0
            config, workspace_bytes = info(library, m)
            workspace = torch.empty(max(128, workspace_bytes), device=device, dtype=torch.uint8)
            output = torch.full((m + 1, N), float("nan"), device=device, dtype=torch.bfloat16)
            dispatch(library, m, workspace, a, a_scale, b, b_scale, output[:m], stream)
            dot = (a.double() @ b.double().T).float()
            if config.startswith("vllm_repro_sm90_") or config.endswith("_scale_broadcast"):
                reference = ((dot * b_scale[None, :]) * a_scale[:, None]).bfloat16()
            elif config.startswith("native_sm90_"):
                reference = ((dot * a_scale[:, None]) * b_scale[None, :]).bfloat16()
            else:
                # Adaptive mode retains V7's small-N epilogue multiplication order.
                reference = (dot * (a_scale[:, None] * b_scale[None, :])).bfloat16()
            torch.testing.assert_close(output[:m], reference, rtol=0, atol=0)
            assert output[m].isnan().all().item(), f"M={m} wrote beyond output"
            print(f"M={m} {config} exact BF16 and output guard verified", flush=True)


if __name__ == "__main__":
    main()
