#!/usr/bin/env python3
"""Generate a minimal Dispatcher for the fixed 4096x4096 baseline shapes."""

import argparse
import contextlib
import importlib.util
import io
import re
import subprocess
import sys
from pathlib import Path


DEFAULT_M = (1, 8, 64, 128, 1024, 8192)
ROW = re.compile(
    r"^INT8 Dispatch: Config=(.*?),\s*M=(\d+),\s*N=(\d+),\s*K=(\d+),\s*time:"
)


def load_toolkit(path):
    spec = importlib.util.spec_from_file_location("mygemm_toolkit", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load toolkit: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mygemm-dir", type=Path, required=True)
    parser.add_argument("--best-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--m", type=int, nargs="+", default=DEFAULT_M)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--k", type=int, default=4096)
    args = parser.parse_args()
    args.mygemm_dir = args.mygemm_dir.resolve()
    args.best_data = args.best_data.resolve()
    args.output_dir = args.output_dir.resolve()

    requested = tuple(dict.fromkeys(args.m))
    if not requested or any(m <= 0 for m in requested):
        parser.error("M values must be positive")
    if not args.best_data.is_file():
        parser.error(f"best data file does not exist: {args.best_data}")

    rows = {}
    for line in args.best_data.read_text(encoding="utf-8").splitlines():
        match = ROW.match(line)
        if not match:
            continue
        config, m, n, k = match.groups()
        m, n, k = map(int, (m, n, k))
        if (n, k) != (args.n, args.k) or m not in requested:
            continue
        if len(config.split()) != 10:
            raise ValueError(f"expected 10 config values for M={m}: {config}")
        if m in rows:
            raise ValueError(f"duplicate best_gemm row for M={m}, N={n}, K={k}")
        rows[m] = line
    missing = sorted(set(requested) - rows.keys())
    if missing:
        raise ValueError(f"best data is missing M values: {missing}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    filtered_log = args.output_dir / "best_gemm.selected.log"
    filtered_log.write_text("\n".join(rows[m] for m in requested) + "\n", encoding="utf-8")

    toolkit_path = (args.mygemm_dir / "scripts" / "toolkit.py").resolve()
    toolkit = load_toolkit(toolkit_path)

    reduce_buffer = io.StringIO()
    with contextlib.redirect_stdout(reduce_buffer):
        toolkit.gen_reduce_func()
    # get_best_reduce's fallback switch has one compiled branch per 128-thread reducer.
    reduce_lines = []
    for line in reduce_buffer.getvalue().splitlines():
        match = re.search(r"reduce_sum<(\d+)\s*,\s*(\d+)>", line)
        if match and int(match.group(1)) == 128 * int(match.group(2)):
            reduce_lines.append(line)
    if len(reduce_lines) != 16:
        raise RuntimeError(f"expected 16 128-thread reducers, generated {len(reduce_lines)}")

    def gen_best(kind):
        return subprocess.run(
            [sys.executable, str(toolkit_path), "gen-best", "--kind", kind, "--log", str(filtered_log)],
            check=True, capture_output=True, text=True,
        ).stdout.splitlines()

    gemm_lines = gen_best("func")
    map_lines = gen_best("map")
    unique_configs = {tuple(rows[m].split("Config=", 1)[1].split(",", 1)[0].split()) for m in requested}
    if len(gemm_lines) != len(unique_configs) or len(map_lines) != len(requested):
        raise RuntimeError("toolkit did not generate exactly one function and map entry per requested M")

    template_file = args.output_dir / "func.selected.data"
    template_file.write_text("\n".join((*reduce_lines, *gemm_lines)) + "\n", encoding="utf-8")
    best_map_file = args.output_dir / "best_map.selected.data"
    best_map_file.write_text("\n".join(map_lines) + "\n", encoding="utf-8")

    subprocess.run(
        [sys.executable, str(toolkit_path), "split", "--lines-per-file", "4",
         "--template-file", str(template_file), "--code-gen-dir", str(args.output_dir / "code_gen"),
         "--best-map", str(best_map_file)],
        cwd=args.output_dir, check=True,
    )
    print(f"generated {len(gemm_lines)} fixed GEMM entries and {len(reduce_lines)} reducers in {args.output_dir / 'code_gen'}")


if __name__ == "__main__":
    main()
