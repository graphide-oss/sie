#!/usr/bin/env python3
"""Run a pytest selection across parallel file-level worker shards."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

_VALUE_FLAGS = frozenset({"-c", "-k", "-m", "-o", "--ignore", "--ignore-glob", "--rootdir"})
_SUMMARY_RE = re.compile(r"(\d+)\s+(passed|failed|skipped|deselected|xfailed|xpassed|error|errors)")


def split_pytest_args(argv: list[str]) -> list[str]:
    """Return only option flags (dropping positional test paths)."""
    opts: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in _VALUE_FLAGS and i + 1 < len(argv):
            opts.extend([arg, argv[i + 1]])
            i += 2
            continue
        if arg.startswith("-"):
            opts.append(arg)
            i += 1
            continue
        i += 1
    return opts


def collect_file_weights(argv: list[str]) -> list[tuple[str, int]]:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-c", "pyproject.toml", "--collect-only", "-q", *argv],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode not in (0, 5):
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit(proc.returncode)
    counts: Counter[str] = Counter()
    for line in proc.stdout.splitlines():
        if "::" not in line or line.startswith(("=", "-", " ")):
            continue
        file_path = line.split("::", 1)[0]
        if file_path.endswith(".py"):
            counts[file_path] += 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def pack_shards(weighted_files: list[tuple[str, int]], workers: int) -> list[list[str]]:
    shard_count = min(workers, len(weighted_files))
    loads = [0] * shard_count
    shards: list[list[str]] = [[] for _ in range(shard_count)]
    for path, weight in weighted_files:
        idx = min(range(shard_count), key=loads.__getitem__)
        shards[idx].append(path)
        loads[idx] += weight
    return shards


def main() -> int:
    argv = sys.argv[1:]
    workers = max(1, int(os.environ.get("SIE_PYTEST_WORKERS", "1")))
    weighted_files = collect_file_weights(argv)
    if workers <= 1 or len(weighted_files) <= 1:
        return subprocess.run(
            [sys.executable, "-m", "pytest", "-c", "pyproject.toml", *argv],
            check=False,
        ).returncode

    opts = split_pytest_args(argv)
    shards = pack_shards(weighted_files, workers)
    total_collected = sum(w for _, w in weighted_files)
    print(f"Sharding {total_collected} collected tests across {len(shards)} parallel workers ({len(weighted_files)} files)")

    worker_env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }

    def run_shard(item: tuple[int, list[str]]) -> tuple[int, int, str, str]:
        idx, files = item
        cmd = [sys.executable, "-m", "pytest", "-c", "pyproject.toml", *opts, "-q", "--no-header", *files]
        proc = subprocess.run(cmd, env=worker_env, capture_output=True, text=True, check=False)
        return idx, proc.returncode, proc.stdout, proc.stderr

    totals: Counter[str] = Counter()
    failed_shards: list[tuple[int, int, str, str]] = []
    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
        for idx, rc, out, err in pool.map(run_shard, enumerate(shards, start=1)):
            summary_line = ""
            for line in reversed(out.splitlines()):
                if _SUMMARY_RE.search(line):
                    summary_line = line.strip()
                    for count_str, label in _SUMMARY_RE.findall(line):
                        totals[label] += int(count_str)
                    break
            print(f"  [shard {idx}/{len(shards)}] rc={rc} {summary_line}", flush=True)
            if rc != 0:
                failed_shards.append((idx, rc, out, err))

    if failed_shards:
        for idx, rc, out, err in failed_shards:
            print(f"\n=== FAILED SHARD {idx} (rc={rc}) ===", file=sys.stderr)
            if out:
                sys.stderr.write(out)
            if err:
                sys.stderr.write(err)
        return 1

    parts = [f"{totals[k]} {k}" for k in ("passed", "skipped", "deselected", "xfailed", "xpassed") if totals[k]]
    print("== " + ", ".join(parts) + " ==", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
