#!/usr/bin/env python3
"""Paired H100 benchmark, with one isolated persistent process per version.

Do not load different versions into one process: GNU_UNIQUE dispatcher singletons
can otherwise be coalesced by the ELF loader, silently benchmarking one version.
"""
import argparse
import contextlib
import csv
import ctypes as ct
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path('/home/gehongyu/mygemm_h100_ab')
MS = (1, 8, 16, 32, 64, 128, 1024, 8192)
N = K = 4096


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def worker(version, iterations):
    # Reserve stdout exclusively for JSON IPC, including native library prints.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    try:
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
            raise RuntimeError('Select an H100 using CUDA_VISIBLE_DEVICES')
        base = module('base_bench', ROOT/'mygemm/v6/experiments/h100_w8a8/bench_mygemm.py')
        timing = module('timing', ROOT/'mygemm/v6/bench_cutlass_int8.py')
        if version < 8:
            lib = base.load_library(ROOT/f'mygemm/v{version}/build/cmake/libmygemm_fixed_best.so')
        else:
            latest_dir = (ROOT/'results/latest/current').resolve(strict=True)
            lib = ct.CDLL(str(latest_dir/'stages/cmake/libmygemm_latest.so'))
            lib.mygemm_full_get_info.argtypes = [ct.c_int]*4 + [ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t)]
            lib.mygemm_full_get_info.restype = ct.c_int
            lib.mygemm_full_run.argtypes = [ct.c_int]*4 + [ct.c_void_p]*7
            lib.mygemm_full_run.restype = ct.c_int
            lib.mygemm_latest_last_error.restype = ct.c_char_p
            with (latest_dir/'best_config.csv').open() as f:
                entries = {(int(r['M']), int(r['N']), int(r['K'])): r for r in csv.DictReader(f)}
            for m in MS:
                if (m, N, K) not in entries:
                    raise RuntimeError(f'Latest configuration missing M={m}, N={N}, K={K}')
        device = torch.device('cuda')
        stream = torch.cuda.Stream()
        cache = torch.empty(256*1024*1024, dtype=torch.uint8, device=device)
        # Every process creates exactly the same weight and scales. Per-M seeds
        # also make A independent of request order and version initialization.
        torch.manual_seed(42)
        weight = torch.randint(-128, 128, (N, K), dtype=torch.int8, device=device)
        b_scale = torch.rand(N, device=device).mul_(0.009).add_(0.001)
        torch.cuda.synchronize(device)
        print(json.dumps({'ready': True, 'version': version, 'pid': os.getpid()}), file=protocol)
        current_m = None
        with torch.inference_mode():
            for line in sys.stdin:
                request = json.loads(line)
                if request.get('shutdown'):
                    break
                m = int(request['m'])
                if m not in MS:
                    raise ValueError(f'Unsupported M={m}')
                if m != current_m:
                    torch.manual_seed(42 + m)
                    a = torch.randint(-128, 128, (m, K), dtype=torch.int8, device=device)
                    a_scale = torch.rand(m, device=device).mul_(0.009).add_(0.001)
                    if version < 8:
                        config, size = base.info(lib, m)
                    else:
                        mode = int(entries[m, N, K]['mode'])
                        config_buffer = ct.create_string_buffer(256)
                        size_buffer = ct.c_size_t()
                        if lib.mygemm_full_get_info(mode, m, N, K, config_buffer, len(config_buffer), ct.byref(size_buffer)):
                            raise RuntimeError(lib.mygemm_latest_last_error().decode())
                        config, size = config_buffer.value.decode(), size_buffer.value
                    workspace = torch.empty(max(128, size), dtype=torch.uint8, device=device)
                    if version < 8:
                        def op(out, aa, bb, sa, sb, bias):
                            base.dispatch(lib, m, workspace, aa, sa, bb, sb, out, torch.cuda.current_stream(device))
                    else:
                        def op(out, aa, bb, sa, sb, bias):
                            ptrs = (workspace.data_ptr(), aa.data_ptr(), sa.data_ptr(), bb.data_ptr(), sb.data_ptr(),
                                    out.data_ptr(), torch.cuda.current_stream(device).cuda_stream)
                            if lib.mygemm_full_run(mode, m, N, K, *map(ct.c_void_p, ptrs)):
                                raise RuntimeError(lib.mygemm_latest_last_error().decode())
                    current_m = m
                # Preserve the existing helper's warmup, cache flushing, CUDA
                # event timing and sampled correctness checks for each request.
                us = float(timing.benchmark(torch, op, stream, cache, a, weight, a_scale, b_scale, iterations))
                torch.cuda.synchronize(device)
                if not math.isfinite(us) or us <= 0:
                    raise RuntimeError(f'Invalid timing: {us}')
                print(json.dumps({'version': version, 'm': m, 'config': config,
                                  'workspace_bytes': size, 'us': us}), file=protocol)
    except BaseException as exc:
        print(json.dumps({'error': str(exc), 'traceback': traceback.format_exc()}), file=protocol)
        return 1
    finally:
        protocol.close()
    return 0


def read_response(proc, version):
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f'v{version} worker exited unexpectedly (returncode={proc.poll()}); see stderr')
    try:
        response = json.loads(line)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f'v{version} invalid worker response: {line!r}') from exc
    if 'error' in response:
        raise RuntimeError(f"v{version} worker failed: {response['error']}\n{response.get('traceback', '')}")
    if response.get('version') != version:
        raise RuntimeError(f'v{version} received mismatched response: {response}')
    return response


def stop_workers(workers):
    # Shutdown all processes even when one worker crashed or an interrupt occurs.
    for proc in workers.values():
        if proc.poll() is None:
            try:
                proc.stdin.write('{"shutdown": true}\n')
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
    for proc in workers.values():
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        proc.stdin.close()
        proc.stdout.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--rounds', type=int, default=6)
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--worker', type=int, choices=range(1, 9), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.rounds, args.iterations) < 1:
        parser.error('rounds and iterations must be positive')
    if args.worker is not None:
        return worker(args.worker, args.iterations)
    if args.output_dir is None:
        parser.error('--output-dir is required')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    workers = {}
    try:
        for v in range(1, 9):
            proc = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                                     '--worker', str(v), '--iterations', str(args.iterations)],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
            workers[v] = proc
            response = read_response(proc, v)
            if response.get('ready') is not True:
                raise RuntimeError(f'v{v} failed to initialize: {response}')
            print(f"[worker] v{v} pid={response['pid']} isolated library ready", flush=True)
        with (args.output_dir/'timings.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(('M','N','K','version','round','config','workspace_bytes','us','tflops'))
            for m in MS:
                for rnd in range(args.rounds):
                    order = list(range(1, 9))
                    shift = rnd % len(order)
                    order = order[shift:] + order[:shift]
                    for v in order:
                        proc = workers[v]
                        proc.stdin.write(json.dumps({'m': m}) + '\n')
                        proc.stdin.flush()
                        # Blocking IPC ensures only one worker benchmarks on GPU.
                        result = read_response(proc, v)
                        if result.get('m') != m:
                            raise RuntimeError(f'v{v} received result for wrong M: {result}')
                        us = float(result['us'])
                        writer.writerow((m,N,K,f'v{v}',rnd+1,result['config'],result['workspace_bytes'],
                                         f'{us:.6f}',f'{2*m*N*K/(us*1e6):.6f}'))
                        f.flush()
                        print(f'M={m} v{v} round={rnd+1} {us:.3f} us', flush=True)
        print('Completed:', args.output_dir, flush=True)
    finally:
        stop_workers(workers)
    return 0


if __name__ == '__main__':
    sys.exit(main())
