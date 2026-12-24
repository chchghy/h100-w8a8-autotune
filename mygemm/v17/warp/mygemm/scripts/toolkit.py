#!/usr/bin/env python3
"""Code generation and H100 resource filtering for the per-channel GEMM tuner."""

import argparse
import concurrent.futures
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REDUCE_TILES = tuple(range(2, 33, 2))
REDUCE_THREAD_COUNTS = (32, 64, 128)
SWIZZLE_MASKS = (0, 1)
M_PER_BLOCK_CANDIDATES = (8, 16, 24, 32, 48, 64, 96)
N_PER_BLOCK_CANDIDATES = (8, 16, 32, 64, 128)
M_PER_WARP_CANDIDATES = (8, 16, 24, 32, 48)
N_PER_WARP_CANDIDATES = (8, 16, 32, 64)
MAX_WARPS_PER_BLOCK = 32
MOTHER_SHARED_LIMIT = 128 * 1024
H100_SHARED_LIMIT = 227 * 1024
MOTHER_BASE_TILES = ((8, 8, 8, 8), (16, 16, 8, 8), (32, 32, 16, 16), (48, 64, 24, 32))
CONFIG_RE = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$")
DISPATCH_RE = re.compile(
    r"^INT8 Dispatch: Config=(.*?),\s*M=(\d+),\s*N=(\d+),\s*K=(\d+),\s*time:\s*([\d.]+)\s*us"
)
TEMPLATE_RE = re.compile(
    r"int8_gemm_perchannel_quant\s*<\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*"
    r"(\d+)\s*,\s*(\d+)\s*,\s*PER_CHANNEL_GEMM_K_ARGS\s*<\s*(\d+)\s*,\s*(\d+)\s*,\s*"
    r"(true|false|0|1)\s*,\s*(\d+)\s*>\s*>"
)


def align_up(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def config_line(config):
    return " ".join(str(value) for value in config)


def template_line(config):
    config = tuple(int(value) if isinstance(value, bool) else value for value in config)
    mb, nb, mw, nw, grid, swizzle, split, slice_count, dynamic, slice_size = config
    return (
        f"template void int8_gemm_perchannel_quant<{mb}, {nb}, {mw}, {nw}, {grid}, {swizzle}, "
        f"PER_CHANNEL_GEMM_K_ARGS<{split}, {slice_count}, {'true' if dynamic else 'false'}, {slice_size}>>"
        f"(void* workspace, void const* A_ptr, void const* SFA_ptr, void const* B_ptr, "
        f"void const* SFB_ptr, void* C_ptr, int M, int N, int K, cudaStream_t stream);"
        f" // H100_TEMPLATE: {config_line(config)}"
    )


def parse_template(line):
    match = TEMPLATE_RE.search(line)
    if not match:
        raise ValueError(f"cannot parse GEMM template declaration: {line}")
    values = [int(value) if value not in ("true", "false") else (value == "true") for value in match.groups()]
    values[8] = int(values[8])
    return tuple(values)


def gen_reduce_func():
    for tile in REDUCE_TILES:
        for threads in REDUCE_THREAD_COUNTS:
            block = tile * threads
            print(f"template void reduce_sum<{block}, {tile}>(void* result, void const* vectors, "
                  f"uint32_t batch, size_t size, cudaStream_t stream);")


_OPT_INDICES = {1: (7, 9), 2: (6,), 3: (4,), 4: (5,)}
_BOOL_MAP = {"true": 1, "false": 0}


def gen_base_gemm_func():
    for config in sorted(stock_configs()):
        print(template_line(config))


def mask_template_tuple(template_tuple, enable_opt_1, enable_opt_2, enable_opt_3, enable_opt_4):
    if enable_opt_1 and enable_opt_2 and enable_opt_3 and enable_opt_4:
        enable_opt_4 = False
    if enable_opt_1 and enable_opt_2 and enable_opt_3:
        enable_opt_3 = False
    elif enable_opt_1 and enable_opt_2:
        enable_opt_2 = False
    elif enable_opt_1:
        enable_opt_1 = False

    masked = list(template_tuple)
    for opt_level, enabled in ((1, enable_opt_1), (2, enable_opt_2), (3, enable_opt_3), (4, enable_opt_4)):
        if not enabled:
            for index in _OPT_INDICES[opt_level]:
                masked[index] = "mask"
    return tuple(_BOOL_MAP.get(value, value) for value in masked)


def gen_gemm_func(K, k_split_count_list, k_slice_count_list, k_slice_size_list,
                  enable_opt_1, enable_opt_2, enable_opt_3, enable_opt_4,
                  config_dict, gemms_info):
    print(f"{K=}, {k_split_count_list=}, {k_slice_size_list=}, {k_slice_count_list=}")
    for m_per_block in M_PER_BLOCK_CANDIDATES:
        for n_per_block in N_PER_BLOCK_CANDIDATES:
            if (m_per_block / n_per_block >= 3) or (m_per_block >= 64 and m_per_block / n_per_block >= 2):
                continue
            for m_per_warp in M_PER_WARP_CANDIDATES:
                for n_per_warp in N_PER_WARP_CANDIDATES:
                    if m_per_block % m_per_warp or n_per_block % n_per_warp:
                        continue
                    slice_counts = k_slice_count_list if enable_opt_1 else [1]
                    slice_sizes = k_slice_size_list if enable_opt_1 else k_slice_size_list[:1]
                    split_counts = k_split_count_list if enable_opt_2 else [1]
                    for k_slice_count in slice_counts:
                        for k_slice_size in slice_sizes:
                            for k_split_count in split_counts:
                                for k_dynamic_offset in (True,):
                                    for grid in ([0, 1] if enable_opt_3 else [0]):
                                        for swizzle in ([0, 1] if enable_opt_4 else [0]):
                                            config = (
                                                m_per_block, n_per_block, m_per_warp, n_per_warp,
                                                grid, swizzle, k_split_count, k_slice_count,
                                                k_dynamic_offset, k_slice_size,
                                            )
                                            if config_dict and mask_template_tuple(
                                                config, enable_opt_1, enable_opt_2, enable_opt_3, enable_opt_4
                                            ) not in config_dict:
                                                continue
                                            if K % (k_slice_count * k_slice_size):
                                                continue
                                            if K // (k_slice_count * k_slice_size) < k_split_count:
                                                continue
                                            if k_slice_size % 128:
                                                continue

                                            chunk = k_slice_count * k_slice_size
                                            a_sm_bytes = align_up(m_per_block * (chunk + 16), 128)
                                            b_sm_bytes = align_up(n_per_block * (chunk + 16), 128)
                                            a_scale_bytes = align_up(m_per_block * 4, 128)
                                            b_scale_bytes = align_up(n_per_block * 4, 128)
                                            sm_bytes = (a_sm_bytes + b_sm_bytes) * 2 + a_scale_bytes + b_scale_bytes
                                            reduce_bytes = align_up(k_slice_count * m_per_block * (n_per_block + 4) * 4, 128)
                                            if max(sm_bytes, reduce_bytes) > MOTHER_SHARED_LIMIT:
                                                continue

                                            warp_count = (n_per_block // n_per_warp) * (m_per_block // m_per_warp) * k_slice_count
                                            if warp_count > 32:
                                                continue
                                            a_warp_count = warp_count
                                            while a_warp_count > 0:
                                                bytes_per_ldg = a_warp_count * 32 * 4
                                                if bytes_per_ldg % chunk == 0 or chunk % bytes_per_ldg == 0:
                                                    break
                                                a_warp_count -= 1
                                            if a_warp_count <= 0:
                                                continue
                                            a_bytes_per_ldg = 4 * a_warp_count * 32
                                            if (m_per_block * chunk % a_bytes_per_ldg or
                                                    (a_bytes_per_ldg % chunk and chunk % a_bytes_per_ldg)):
                                                continue

                                            b_warp_count = warp_count
                                            while b_warp_count > 0:
                                                bytes_per_ldg = b_warp_count * 32 * 4
                                                if bytes_per_ldg % chunk == 0 or chunk % bytes_per_ldg == 0:
                                                    break
                                                b_warp_count -= 1
                                            if b_warp_count <= 0:
                                                continue
                                            b_bytes_per_ldg = 4 * b_warp_count * 32
                                            if (n_per_block * chunk % b_bytes_per_ldg or
                                                    (b_bytes_per_ldg % chunk and chunk % b_bytes_per_ldg)):
                                                continue

                                            lds_size = 8 if k_split_count == 1 and n_per_block >= 64 else 4
                                            c_warp_elems = warp_count * 32 // k_slice_count
                                            if m_per_block * n_per_block % c_warp_elems:
                                                continue
                                            if (m_per_block * n_per_block // c_warp_elems) % (lds_size // 4):
                                                continue

                                            local_memory_size = 0
                                            thread_registers = 0
                                            resource_config = tuple(int(value) if isinstance(value, bool) else value
                                                                    for value in config)
                                            if gemms_info:
                                                data_list = gemms_info.get(resource_config)
                                                if not data_list:
                                                    continue
                                                for data in data_list:
                                                    local_memory_size = max(local_memory_size, data["local_memory_size"])
                                                    thread_registers = max(thread_registers, data["thread_regfile_size"])
                                            if local_memory_size > 0:
                                                continue
                                            if ((warp_count > 16 and thread_registers > 64) or
                                                    (warp_count <= 16 and thread_registers >= 128)):
                                                continue
                                            print(template_line(config))


def k_search_space(K):
    if K <= 0 or K % 128:
        raise ValueError(f"K must be positive and divisible by 128 for 0827-compatible tuning, got {K}")

    max_split = min(16, K // 128)
    split_counts = [split for split in range(1, max_split + 1) if max_split % split == 0]

    max_chunk = min(1024, K)
    slice_counts = set()
    slice_sizes = set()
    for chunk in range(128, max_chunk + 1, 128):
        if K % chunk:
            continue
        for count in range(1, min(8, chunk // 128) + 1):
            if chunk % count == 0 and chunk // count >= 128 and (chunk // count) % 128 == 0:
                slice_counts.add(count)
                slice_sizes.add(chunk // count)
    return split_counts, sorted(slice_counts), sorted(slice_sizes)


def mother_shape_ok(mb, nb):
    ratio = mb / nb
    return not (ratio >= 3 or (mb >= 64 and ratio >= 2))


def dynamic_shared_bytes(mb, nb, slices, slice_size):
    """H100 kernel's actual dynamic shared-memory allocation."""
    chunk = slices * slice_size
    gemm_bytes = 2 * (mb + nb) * (chunk + 16)
    reduce_bytes = 4 * slices * mb * (nb + 4) if slices > 1 else 0
    return max(gemm_bytes, reduce_bytes) + 4 * (mb + nb)


def mother_shared_bytes(mb, nb, slices, slice_size):
    """0827 offline candidate cap, including its 128-byte row alignment."""
    chunk = slices * slice_size
    a_sm_bytes = align_up(mb * (chunk + 16), 128)
    b_sm_bytes = align_up(nb * (chunk + 16), 128)
    a_scale_sm_bytes = align_up(mb * 4, 128)
    b_scale_sm_bytes = align_up(nb * 4, 128)
    gemm_bytes = (a_sm_bytes + b_sm_bytes) * 2 + a_scale_sm_bytes + b_scale_sm_bytes
    reduce_bytes = align_up(slices * mb * (nb + 4) * 4, 128)
    return max(gemm_bytes, reduce_bytes)


def mother_async_warp_count(warps, chunk):
    """Largest 0827 async-loader warp group with an integral tile ratio."""
    for async_warps in range(warps, 0, -1):
        bytes_per_ldg = async_warps * 32 * 4
        if bytes_per_ldg % chunk == 0 or chunk % bytes_per_ldg == 0:
            return async_warps
    return 0


def mother_loader_shuffle_ok(mb, nb, split, slices, chunk, warps):
    """Preserve 0827 loader/C-layout candidate predicates as search policy.

    These checks reproduce the mother tuner's selected async-warp packing and
    shuffle-C divisibility. CUDA does not require Tang's loader packing, but
    retaining the predicates keeps the pre-ptxas candidate policy comparable.
    """
    a_warps = mother_async_warp_count(warps, chunk)
    b_warps = mother_async_warp_count(warps, chunk)
    if not a_warps or not b_warps:
        return False
    a_ldg_bytes = 4 * a_warps * 32
    b_ldg_bytes = 4 * b_warps * 32
    if mb * chunk % a_ldg_bytes or nb * chunk % b_ldg_bytes:
        return False
    if ((a_ldg_bytes % chunk and chunk % a_ldg_bytes)
            or (b_ldg_bytes % chunk and chunk % b_ldg_bytes)):
        return False

    # 0827 partitions C across warps excluding the K-slice dimension.
    c_warp_elems = warps * 32 // slices
    lds_elem_size = 8 if split == 1 and nb >= 64 else 4
    floats_per_lds = lds_elem_size // 4
    if mb * nb % c_warp_elems:
        return False
    if (mb * nb // c_warp_elems) % floats_per_lds:
        return False
    return True


def valid_config(config, K):
    mb, nb, mw, nw, grid, swizzle, split, slices, dynamic, slice_size = config
    if K <= 0 or K % 128:
        return False
    if min(config) < 0 or not all((mb, nb, mw, nw, split, slices, slice_size)):
        return False
    if (mw not in M_PER_WARP_CANDIDATES or nw not in N_PER_WARP_CANDIDATES
            or mb % mw or nb % nw):
        return False
    if mb not in M_PER_BLOCK_CANDIDATES or nb not in N_PER_BLOCK_CANDIDATES or not mother_shape_ok(mb, nb):
        return False
    split_counts, slice_counts, slice_sizes = k_search_space(K)
    if slices not in slice_counts or slice_size not in slice_sizes:
        return False
    warps = (mb // mw) * (nb // nw) * slices
    if not 1 <= warps <= MAX_WARPS_PER_BLOCK:
        return False
    chunk = slices * slice_size
    if K % chunk or split not in split_counts or K // chunk < split:
        return False
    if not mother_loader_shuffle_ok(mb, nb, split, slices, chunk, warps):
        return False
    if grid not in (0, 1) or swizzle not in (0, 1) or dynamic not in (0, 1):
        return False
    if mother_shared_bytes(mb, nb, slices, slice_size) > MOTHER_SHARED_LIMIT:
        return False
    if dynamic_shared_bytes(mb, nb, slices, slice_size) > H100_SHARED_LIMIT:
        return False
    return True


def stock_configs(K=None):
    """The four 0827 static-offset kernels are benchmarked in every stage."""
    result = set()
    for mb, nb, mw, nw in MOTHER_BASE_TILES:
        config = (mb, nb, mw, nw, 0, 0, 1, 1, 0, 128)
        if K is None or valid_config(config, K):
            result.add(config)
    return result


def parse_config_file(path):
    configs = set()
    with open(path, encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            match = CONFIG_RE.match(line)
            if match:
                configs.add(tuple(int(value) for value in match.groups()))
            elif line.strip():
                raise ValueError(f"{path}:{line_number}: expected ten integer config fields")
    return sorted(configs)


def cmd_gen_func(args):
    gen_reduce_func()
    gen_base_gemm_func()
    K = args.k
    if K is None:
        return

    if K <= 0 or K % 128:
        raise ValueError(f"K must be positive and divisible by 128, got {K}")
    if args.stage is not None:
        for index in range(1, args.stage + 1):
            setattr(args, f"enable_opt_{index}", True)
    args.enable_opt_1 = args.enable_opt_1 or args.enable_opt_2 or args.enable_opt_3 or args.enable_opt_4
    args.enable_opt_2 = args.enable_opt_2 or args.enable_opt_3 or args.enable_opt_4
    args.enable_opt_3 = args.enable_opt_3 or args.enable_opt_4

    max_split_count = min(16, K // 128)
    split_counts = [split for split in range(1, max_split_count + 1) if max_split_count % split == 0]
    slice_counts = set()
    slice_sizes = set()
    for chunk in range(128, min(1024, K) + 1, 128):
        if K % chunk == 0:
            for count in range(1, min(8, chunk // 128) + 1):
                if chunk % count == 0 and chunk // count >= 128 and (chunk // count) % 128 == 0:
                    slice_counts.add(count)
                    slice_sizes.add(chunk // count)

    config_dict = set()
    if args.config_file:
        with open(args.config_file, encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                match = CONFIG_RE.match(line)
                if not match:
                    raise ValueError(f"{args.config_file}:{line_number}: expected ten integer config fields")
                config = tuple(int(value) for value in match.groups())
                config_dict.add(mask_template_tuple(
                    config, args.enable_opt_1, args.enable_opt_2, args.enable_opt_3, args.enable_opt_4
                ))

    gemms_info = defaultdict(list)
    if args.asm_file:
        with open(args.asm_file, encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if len(record.get("template", ())) != 10:
                    raise ValueError(f"{args.asm_file}:{line_number}: invalid H100 template resource record")
                key = tuple(int(value) for value in record["template"])
                gemms_info[key].append(record)

    gen_gemm_func(
        K, split_counts, sorted(slice_counts), sorted(slice_sizes),
        args.enable_opt_1, args.enable_opt_2, args.enable_opt_3, args.enable_opt_4,
        config_dict, gemms_info,
    )


def cmd_dump(args):
    groups = defaultdict(dict)
    order = 0
    with open(args.log, encoding="utf-8") as source:
        for line in source:
            line = line.rstrip("\n")
            match = DISPATCH_RE.match(line)
            if not match:
                continue
            config = " ".join(match.group(1).split())
            m, n, k = match.group(2, 3, 4)
            time_us = float(match.group(5))
            items = groups[(m, n, k)]
            previous = items.get(config)
            if previous is None or time_us < previous[0]:
                items[config] = (time_us, line, order)
            order += 1
    for index, (key, items) in enumerate(sorted(groups.items(), key=lambda item: tuple(map(int, item[0])))):
        m, n, k = key
        ranked = sorted(items.values(), key=lambda item: (item[0], item[2]))
        print(f"=== M={m}, N={n}, K={k} (Top {args.limit} / unique configs: {len(ranked)}) ===")
        for _, line, _ in ranked[:args.limit]:
            print(line)
        if index + 1 < len(groups):
            print()


def ranked_configs(path, limit):
    groups = defaultdict(dict)
    order = 0
    with open(path, encoding="utf-8") as source:
        for line in source:
            match = DISPATCH_RE.match(line.strip())
            if not match:
                continue
            config = tuple(int(value) for value in match.group(1).split())
            if len(config) != 10:
                continue
            shape = tuple(map(int, match.group(2, 3, 4)))
            time_us = float(match.group(5))
            old = groups[shape].get(config)
            if old is None or time_us < old[0]:
                groups[shape][config] = (time_us, order)
            order += 1
    selected = set()
    for configs in groups.values():
        selected.update(config for config, _ in sorted(configs.items(), key=lambda item: item[1])[:limit])
    return sorted(selected)


def cmd_configs(args):
    configs = ranked_configs(args.log, args.limit)
    if not configs:
        raise ValueError(f"no INT8 Dispatch configs found in {args.log}")
    Path(args.output).write_text("".join(config_line(config) + "\n" for config in configs), encoding="utf-8")


def _parse_best_logs(paths):
    best = {}
    for path in paths:
        with open(path, encoding="utf-8") as source:
            for line in source:
                match = DISPATCH_RE.match(line.strip())
                if not match:
                    continue
                values = tuple(int(value) for value in match.group(1).split())
                if len(values) != 10:
                    raise ValueError(f"unsupported config in best result: {line.rstrip()}")
                m, n, k = map(int, match.group(2, 3, 4))
                if not valid_config(values, k):
                    raise ValueError(
                        f"{path}: config is incompatible with the warp mma.m8n8k16 backend "
                        f"(possibly stale WGMMA best_gemm_data): {config_line(values)}; "
                        "rerun autotune.sh to regenerate best_gemm_data before gen-best. "
                        "The existing data file was not modified."
                    )
                best[(n, k, m)] = values
    return best


def _config_cpp(config):
    mb, nb, mw, nw, grid, swizzle, split, slices, dynamic, size = config
    return f"{mb}, {nb}, {mw}, {nw}, {grid}, {swizzle}, PER_CHANNEL_GEMM_K_ARGS<{split}, {slices}, {'true' if dynamic else 'false'}, {size}>"


def cmd_gen_best(args):
    paths = sorted({path for pattern in args.log for path in glob.glob(pattern)})
    if not paths:
        raise ValueError(f"no matching best result files: {args.log}")
    best = _parse_best_logs(paths)
    if not best:
        raise ValueError(f"no INT8 Dispatch rows in {args.log}")
    if args.kind == "func":
        for config in sorted(set(best.values())):
            print(template_line(config).split(" // H100_TEMPLATE:")[0])
        return
    for (n, k, m), config in sorted(best.items()):
        cpp = _config_cpp(config)
        print(f"best_gemm_map[Dispatcher::BestGemmConfig{{{n}, {k}}}][{m}] = "
              f"std::make_pair(&int8_gemm_perchannel_quant<{cpp}>, "
              f"Dispatcher::Config::create<{cpp}>());")


def _clear_generated_sources(directory):
    for pattern in ("int8_gemm_instance_*.cu", "init_gemm_*.cpp", "init_best_gemm_*.cpp", "init_reduce.cpp", "init_dispatcher.cpp"):
        for path in directory.glob(pattern):
            path.unlink()


def cmd_split(args):
    source = Path(args.template_file)
    directory = Path(args.code_gen_dir)
    lines = [line.rstrip() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    unique = []
    seen = set()
    for line in lines:
        if "int8_gemm_perchannel_quant" in line:
            key = ("gemm", parse_template(line))
        elif "reduce_sum" in line:
            match = re.search(r"reduce_sum<(\d+)\s*,\s*(\d+)>", line)
            key = ("reduce", tuple(map(int, match.groups())))
        else:
            key = ("line", line)
        if key not in seen:
            unique.append(line)
            seen.add(key)
    lines = unique
    if args.lines_per_file <= 0:
        raise ValueError("--lines-per-file must be positive")
    directory.mkdir(parents=True, exist_ok=True)
    _clear_generated_sources(directory)

    gemm_groups = defaultdict(list)
    reduce_lines = []
    for line in lines:
        if "int8_gemm_perchannel_quant" in line:
            config = parse_template(line)
            key = "_".join(str(field).zfill(3) for field in config[:5])
            gemm_groups[key].append(line)
        elif "reduce_sum" in line:
            reduce_lines.append(line)

    chunks = [lines[i:i + args.lines_per_file] for i in range(0, len(lines), args.lines_per_file)]
    for index, chunk in enumerate(chunks):
        content = '#include "int8_gemm.cuh"\nnamespace deepseek_gemm { namespace mygemm {\n'
        content += "\n".join(chunk) + "\n}}\n"
        (directory / f"int8_gemm_instance_{index:07}.cu").write_text(content, encoding="utf-8")

    declarations = []
    calls = []
    for key, group in sorted(gemm_groups.items()):
        name = f"init_gemm_{key}"
        entries = []
        for line in group:
            config = parse_template(line)
            cpp = _config_cpp(config)
            entries.append(f"    gemm_map[Dispatcher::Config::create<{cpp}>()] = "
                           f"&int8_gemm_perchannel_quant<{cpp}>;")
        cpp = '#include "int8_gemm.h"\nnamespace deepseek_gemm { namespace mygemm {\n'
        cpp += f"void {name}(Dispatcher::GEMM_MAP& gemm_map) {{\n" + "\n".join(entries) + "\n}\n}}\n"
        (directory / f"{name}.cpp").write_text(cpp, encoding="utf-8")
        declarations.append(f"void {name}(Dispatcher::GEMM_MAP&);")
        calls.append(f"    {name}(gemm_map);")

    reduce_entries = []
    for line in reduce_lines:
        match = re.search(r"reduce_sum<(\d+)\s*,\s*(\d+)>", line)
        if not match:
            raise ValueError(f"cannot parse reduce declaration: {line}")
        reduce_entries.append(f"    reduce_map[Dispatcher::ReduceConfig{{{match.group(1)}, {match.group(2)}}}] = "
                              f"&reduce_sum<{match.group(1)}, {match.group(2)}>;")
    (directory / "init_reduce.cpp").write_text(
        '#include "int8_gemm.h"\nnamespace deepseek_gemm { namespace mygemm {\n'
        "void init_reduce(Dispatcher::REDUCE_MAP& reduce_map) {\n" + "\n".join(reduce_entries) + "\n}\n}}\n",
        encoding="utf-8")

    best_entries = []
    if args.best_map:
        map_path = Path(args.best_map)
        if map_path.exists():
            best_entries = [line.strip() for line in map_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    best = '#include "int8_gemm.h"\nnamespace deepseek_gemm { namespace mygemm {\n'
    best += "void init_best_gemm(Dispatcher::BEST_GEMM_MAP& best_gemm_map) {\n"
    best += "\n".join(f"    {line}" for line in best_entries) + "\n}\n}}\n"
    (directory / "init_best_gemm.cpp").write_text(best, encoding="utf-8")

    init = '#include "int8_gemm.h"\nnamespace deepseek_gemm { namespace mygemm {\n'
    init += "void init_reduce(Dispatcher::REDUCE_MAP&);\nvoid init_best_gemm(Dispatcher::BEST_GEMM_MAP&);\n"
    init += "\n".join(declarations) + "\nvoid Dispatcher::init_in_code_gen() {\n"
    init += "\n".join(calls) + "\n    init_reduce(reduce_map);\n    init_best_gemm(best_gemm_map);\n}\n}}\n"
    (directory / "init_dispatcher.cpp").write_text(init, encoding="utf-8")


def parse_ptxas(text, kernel_symbol="int8_gemm_perchannel_kernel"):
    header = re.compile(
        r"(?m)^.*?Compiling entry function\s+['\"`]?([^'\"`\r\n]+?)['\"`]?\s+for\s+['\"`]?[^'\"`\r\n]+['\"`]?\s*$"
    )
    entries = list(header.finditer(text))
    blocks = [
        (match.group(1), text[match.start():entries[index + 1].start() if index + 1 < len(entries) else len(text)])
        for index, match in enumerate(entries)
        if kernel_symbol in match.group(1)
    ]
    if not blocks:
        return None

    registers = []
    shared = []
    local_memory = []
    for _, block in blocks:
        registers.extend(int(value) for value in re.findall(r"Used\s+(\d+)\s+registers?\b", block))
        shared.extend(int(value) for value in re.findall(r"\b(\d+)\s+bytes\s+smem\b", block))
        local_memory.extend(int(value) for value in re.findall(
            r"(\d+)\s+bytes\s+cumulative stack size\b", block
        ))
        frames = [tuple(map(int, match)) for match in re.findall(
            r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads", block
        )]
        local_memory.extend(stack + stores + loads for stack, stores, loads in frames)
    if not registers:
        return None
    return {
        "thread_regfile_size": max(registers),
        "shared_memory_bytes": max(shared, default=0),
        "local_memory_size": max(local_memory, default=0),
        "functions": len(registers),
    }


def cmd_gen_asm(args):
    directory = Path(args.asm_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for path in directory.glob("int8_gemm_instance_*.o"):
        path.unlink()
    sources = sorted(Path(args.code_dir).glob("int8_gemm_instance_*.cu"))
    sources = [source for source in sources if "H100_TEMPLATE:" in source.read_text(encoding="utf-8")]
    if not sources:
        raise ValueError(f"No generated GEMM candidates found in {args.code_dir}")
    compiler = shutil.which(args.nvcc) if os.path.sep not in args.nvcc else args.nvcc
    if not compiler or not Path(compiler).exists():
        raise ValueError(f"nvcc not found: {args.nvcc}")
    includes = args.include or []

    def compile_one(source):
        source_text = source.read_text(encoding="utf-8")
        markers = re.findall(r"H100_TEMPLATE:\s*((?:\d+\s+){9}\d+)", source_text)
        if len(markers) > 1:
            return {"source": str(source), "error": "exact ptxas mapping needs one GEMM template per source; rerun split with --lines-per-file=1"}
        output = directory / (source.stem + ".o")
        command = [compiler, "-std=c++17", "-O3", "-DNDEBUG", "-arch=sm_90a", "-Xptxas=-v",
                   "-c", str(source.resolve()), "-o", str(output)]
        command.extend(f"-I{path}" for path in includes)
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            return {"source": str(source), "error": result.stdout, "command": command}
        marker = re.search(r"H100_TEMPLATE:\s*((?:\d+\s+){9}\d+)", source_text)
        resources = parse_ptxas(result.stdout)
        if marker and resources is None:
            return {"source": str(source), "error": "ptxas emitted no resource record for GEMM candidate", "command": command}
        if marker:
            config = tuple(int(value) for value in marker.group(1).split())
            mb, nb, mw, nw, _, _, _, slices, _, size = config
            warps = (mb // mw) * (nb // nw) * slices
            register_limit_exceeded = (
                (warps > 16 and resources["thread_regfile_size"] > 64)
                or (warps <= 16 and resources["thread_regfile_size"] >= 128)
            )
            if (resources["local_memory_size"] > 0 or register_limit_exceeded
                    or resources["shared_memory_bytes"] > H100_SHARED_LIMIT
                    or dynamic_shared_bytes(mb, nb, slices, size) > H100_SHARED_LIMIT):
                return {"source": str(source), "rejected": "ptxas resource limit", "template": [int(v) for v in marker.group(1).split()], **resources}
            return {"source": str(source), "template": [int(v) for v in marker.group(1).split()], **resources}
        return None

    records = []
    failures = []
    jobs = min(args.jobs, 16, len(sources))
    if jobs <= 0:
        raise ValueError("--jobs must be positive")
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for result in pool.map(compile_one, sources):
            if not result:
                continue
            if "error" in result:
                failures.append(result)
            elif "rejected" not in result:
                records.append(result)
    for failure in failures:
        print(f"Skipping CUDA candidate {failure['source']}:\n{failure['error']}", file=sys.stderr)
    if not records:
        for failure in failures:
            print(f"No usable GEMM candidate: {failure['source']}", file=sys.stderr)
        raise RuntimeError("nvcc/ptxas accepted no GEMM candidates")
    output = Path(args.output)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    temporary.replace(output)


def cmd_process_asm(args):
    records = []
    with open(args.asm_data_file, encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if "error" in record:
                raise RuntimeError(f"{args.asm_data_file}:{line_number}: {record['error']}")
            if record.get("template"):
                records.append(record)
    output = "".join(json.dumps(record) + "\n" for record in records)
    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)


def main():
    parser = argparse.ArgumentParser(description="Generate and tune per-channel INT8 GEMM for H100")
    subparsers = parser.add_subparsers(dest="command", required=True)
    gen = subparsers.add_parser("gen-func")
    gen.add_argument("--k", type=int)
    gen.add_argument("--stage", type=int, choices=(1, 2, 3, 4))
    gen.add_argument("--config-file")
    gen.add_argument("--asm-file")
    for opt in range(1, 5):
        gen.add_argument(f"--enable-opt-{opt}", action="store_true")
    gen.set_defaults(func=cmd_gen_func)

    dump = subparsers.add_parser("dump")
    dump.add_argument("log")
    dump.add_argument("limit", type=int)
    dump.set_defaults(func=cmd_dump)

    configs = subparsers.add_parser("configs")
    configs.add_argument("--log", required=True)
    configs.add_argument("--limit", type=int, default=60)
    configs.add_argument("--output", required=True)
    configs.set_defaults(func=cmd_configs)

    split = subparsers.add_parser("split")
    split.add_argument("--lines-per-file", type=int, required=True)
    split.add_argument("--template-file", required=True)
    split.add_argument("--code-gen-dir", required=True)
    split.add_argument("--best-map")
    split.set_defaults(func=cmd_split)

    asm = subparsers.add_parser("gen-asm")
    asm.add_argument("--code-dir", required=True)
    asm.add_argument("--asm-dir", required=True)
    asm.add_argument("--output", required=True)
    asm.add_argument("--nvcc", default="nvcc")
    asm.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    asm.add_argument("--include", nargs="*")
    asm.set_defaults(func=cmd_gen_asm)

    process = subparsers.add_parser("process-asm")
    process.add_argument("--asm-data-file", required=True)
    process.add_argument("--output")
    process.set_defaults(func=cmd_process_asm)

    best = subparsers.add_parser("gen-best")
    best.add_argument("--kind", choices=("func", "map"), required=True)
    best.add_argument("--log", nargs="+", required=True)
    best.set_defaults(func=cmd_gen_best)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
