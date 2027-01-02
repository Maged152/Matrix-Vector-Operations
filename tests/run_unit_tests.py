#!/usr/bin/env python3
"""Run all MVOp unit-test executables in parallel.

Unlike ``ctest`` (which starts a separate process for every GoogleTest case),
this runner launches each test executable once. This avoids CUDA context
startup overhead for the thousands of small parameterized test cases. GoogleTest
sharding remains available via ``--max-shards`` but is disabled by default
because concurrent CUDA processes contend heavily on unified-memory GPUs.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


# Suites that are heavy per test case should start early to avoid a long tail.
HEAVY_PREFIXES = (
    "Test_Matrix_Dot",
    "Test_Matrix_Conv",
    "Test_Matrix_Activation",
    "Test_Vector_Conv",
    "Test_Vector_Activation",
)


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def discover_executables(unit_dir: Path, config: str) -> list[Path]:
    config_dir = unit_dir / config
    search_dir = config_dir if config_dir.is_dir() else unit_dir
    if not search_dir.is_dir():
        raise FileNotFoundError(f"Unit-test directory not found: {search_dir}")

    executables: list[Path] = []
    for path in sorted(search_dir.iterdir()):
        if not path.is_file() or not path.name.startswith("Test_"):
            continue
        if os.name == "nt":
            if path.suffix.lower() == ".exe":
                executables.append(path)
        elif "." not in path.name and os.access(path, os.X_OK):
            executables.append(path)

    return executables


def count_tests(executable: Path) -> int:
    env = os.environ.copy()
    env.pop("GTEST_TOTAL_SHARDS", None)
    env.pop("GTEST_SHARD_INDEX", None)
    proc = subprocess.run(
        [str(executable), "--gtest_list_tests"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to list tests for {executable.name} (exit {proc.returncode}):\n"
            f"{proc.stdout}\n{proc.stderr}"
        )
    return sum(
        1
        for line in proc.stdout.splitlines()
        if line.startswith("  ") and line.strip()
    )


def test_count_priority(name: str) -> tuple[int, str]:
    return (0 if name.startswith(HEAVY_PREFIXES) else 1, name)


def run_shard(
    executable: Path, shard: int, shards: int, count: int
) -> tuple[str, float, int, int, str, str]:
    env = os.environ.copy()
    if shards > 1:
        env["GTEST_TOTAL_SHARDS"] = str(shards)
        env["GTEST_SHARD_INDEX"] = str(shard)
    else:
        env.pop("GTEST_TOTAL_SHARDS", None)
        env.pop("GTEST_SHARD_INDEX", None)

    label = executable.name if shards == 1 else f"{executable.name}[{shard + 1}/{shards}]"
    start = time.perf_counter()
    proc = subprocess.run(
        [str(executable), "--gtest_brief=1"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    elapsed = time.perf_counter() - start
    return label, elapsed, count, proc.returncode, proc.stdout, proc.stderr


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=repo_root() / "build" / "cuda_release",
        help="CMake build directory (default: build/cuda_release under repo root).",
    )
    parser.add_argument(
        "--config",
        default="Release",
        help="Multi-config build configuration directory (default: Release).",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=int(os.environ.get("MVOP_TEST_JOBS", min(4, os.cpu_count() or 1))),
        help="Parallel worker processes (default: MVOP_TEST_JOBS or min(4, CPU count)).",
    )
    parser.add_argument(
        "--max-shards",
        type=int,
        default=1,
        help="Maximum GoogleTest shards per executable (default: 1, no sharding).",
    )
    parser.add_argument(
        "--shard-min-tests",
        type=int,
        default=80,
        help="Minimum number of tests per shard when sharding (default: 80).",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.jobs < 1:
        print("--jobs must be positive", file=sys.stderr)
        return 2

    build_dir = args.build_dir.resolve()
    unit_dir = build_dir / "tests" / "unit_tests"
    executables = discover_executables(unit_dir, args.config)
    if not executables:
        print(f"No test executables found in {unit_dir}", file=sys.stderr)
        return 2

    # List test counts in parallel; listing does not initialize CUDA.
    counts: dict[Path, int] = {}
    list_workers = max(1, min(args.jobs, len(executables)))
    with ThreadPoolExecutor(max_workers=list_workers) as executor:
        futures = {executor.submit(count_tests, exe): exe for exe in executables}
        for future in as_completed(futures):
            exe = futures[future]
            counts[exe] = future.result()

    total_tests = sum(counts.values())
    tasks: list[tuple[Path, int, int, int]] = []
    for exe in sorted(executables, key=lambda p: test_count_priority(p.name)):
        count = counts[exe]
        shards = max(1, min(args.max_shards, math.ceil(count / args.shard_min_tests)))
        for shard in range(shards):
            tasks.append((exe, shard, shards, count))

    # Start heavy suites first, then larger suites, to keep the tail short.
    def task_priority(task: tuple[Path, int, int, int]) -> tuple[int, int, str, int]:
        exe, shard, _, count = task
        heavy = 0 if exe.name.startswith(HEAVY_PREFIXES) else 1
        return (heavy, -count, exe.name, shard)

    tasks.sort(key=task_priority)

    print(
        f"Running {total_tests} tests in {len(tasks)} tasks from {len(executables)} "
        f"executables with {args.jobs} workers..."
    )

    failures: list[tuple[str, int, str, str]] = []
    start = time.perf_counter()
    completed = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {
            executor.submit(run_shard, exe, shard, shards, count): (exe, shard, shards)
            for exe, shard, shards, count in tasks
        }
        for future in as_completed(futures):
            exe, shard, shards = futures[future]
            label, elapsed, count, returncode, stdout, stderr = future.result()
            completed += 1
            status = "PASS" if returncode == 0 else "FAIL"
            print(f"[{completed:>3}/{len(tasks)}] {status} {label} ({elapsed:.2f}s)")
            if returncode != 0:
                failures.append((label, count, stdout, stderr))

    wall_time = time.perf_counter() - start
    if failures:
        print(f"\n{len(failures)} task(s) failed in {wall_time:.1f}s:", file=sys.stderr)
        for label, count, stdout, stderr in failures:
            print(f"\n===== FAIL {label} ({count} tests) =====", file=sys.stderr)
            print(stdout, file=sys.stderr)
            if stderr:
                print(stderr, file=sys.stderr)
        return 1

    print(f"\nAll {total_tests} tests passed in {wall_time:.1f}s with {args.jobs} workers.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
