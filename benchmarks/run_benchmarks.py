#!/usr/bin/env python3
"""Configure, build, run, and aggregate the MVOp benchmark executables."""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import io
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable


BASE_FIELDS = [
    "operation",
    "variant",
    "size",
    "param",
    "cpu_ms",
    "gpu_ms",
    "speedup",
    "snr_db",
    "max_error",
    "status",
]
META_FIELDS = ["gpu_name", "date", "git_commit"]
KEY_FIELDS = ["operation", "variant", "size", "param"]
NUMERIC_FIELDS = {"cpu_ms", "gpu_ms", "speedup", "snr_db", "max_error"}
RESULT_HEADER_RE = re.compile(r"^===\s+(.+?)\s+\[(.+?)\]\s+===$")


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_output_path(root: Path, now: _dt.datetime | None = None) -> Path:
    timestamp = (now or _dt.datetime.now()).strftime("%Y%m%d_%H%M%S")
    results_dir = root / "benchmarks" / "results"
    candidate = results_dir / f"bm_result_{timestamp}.csv"
    suffix = 1
    while candidate.exists():
        candidate = results_dir / f"bm_result_{timestamp}_{suffix}.csv"
        suffix += 1
    return candidate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and run the MVOp benchmark executables and write a combined CSV."
    )
    parser.add_argument(
        "--preset",
        default="cuda_release",
        help="CMake configure preset (default: cuda_release)",
    )
    parser.add_argument(
        "--build-dir",
        default=None,
        help="Build directory (default: <repo>/build/<preset>)",
    )
    parser.add_argument(
        "--no-build",
        action="store_true",
        help="Skip CMake configure and build steps",
    )
    parser.add_argument(
        "--filter",
        action="append",
        default=[],
        metavar="NAME",
        help=(
            "Only run benchmark executables whose name contains NAME "
            "(comma-separated names and repeated --filter options are allowed)"
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Output CSV path "
            "(default: <repo>/benchmarks/results/bm_result_<timestamp>.csv)"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=1800.0,
        help="Per-executable timeout in seconds (default: 1800)",
    )
    parser.add_argument(
        "--bench-arg",
        action="append",
        default=[],
        metavar="ARG",
        help=(
            "Additional argument passed to each benchmark executable; use "
            "--bench-arg=--name=value for arguments beginning with a dash"
        ),
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("CSV_A", "CSV_B"),
        default=None,
        help="Compare two result CSV files and print the combined comparison CSV",
    )
    parser.add_argument(
        "--compare-output",
        default=None,
        help="Write the comparison CSV to this path instead of stdout",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=0.0,
        help="Relative tolerance for numeric comparison fields (default: 0.0)",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=0.0,
        help="Absolute tolerance for numeric comparison fields (default: 0.0)",
    )
    args, trailing = parser.parse_known_args(argv)

    if trailing:
        if trailing[0] == "--":
            trailing = trailing[1:]
        args.bench_arg.extend(trailing)

    if args.timeout <= 0.0:
        parser.error("--timeout must be positive")
    if args.rtol < 0.0 or not math.isfinite(args.rtol):
        parser.error("--rtol must be a non-negative finite number")
    if args.atol < 0.0 or not math.isfinite(args.atol):
        parser.error("--atol must be a non-negative finite number")

    return args


def run_command(
    cmd: list[str], cwd: Path, *, capture: bool = False, timeout: float | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        check=False,
        capture_output=capture,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def configure_and_build(args: argparse.Namespace, root: Path, build_dir: Path) -> bool:
    if args.no_build:
        print("Skipping CMake configure and build (--no-build).")
        return True

    if args.build_dir is not None:
        configure_cmd = ["cmake", "--preset", args.preset, "-B", str(build_dir)]
    else:
        configure_cmd = ["cmake", "--preset", args.preset]

    print(f"Configuring: {' '.join(configure_cmd)}", flush=True)
    try:
        configured = run_command(configure_cmd, root)
    except OSError as exc:
        print(f"Failed to launch CMake configure: {exc}", file=sys.stderr)
        return False
    if configured.returncode != 0:
        print(
            f"CMake configure failed with exit code {configured.returncode}.",
            file=sys.stderr,
        )
        return False

    build_cmd = [
        "cmake",
        "--build",
        str(build_dir),
        "--config",
        "Release",
        "--target",
        "benchmarks",
    ]
    print(f"Building: {' '.join(build_cmd)}", flush=True)
    try:
        built = run_command(build_cmd, root)
    except OSError as exc:
        print(f"Failed to launch CMake build: {exc}", file=sys.stderr)
        return False
    if built.returncode != 0:
        print(f"CMake build failed with exit code {built.returncode}.", file=sys.stderr)
        return False
    return True


def discover_benchmarks(build_dir: Path) -> list[Path]:
    if not build_dir.is_dir():
        return []

    suffix = ".exe" if os.name == "nt" else ""
    candidates: list[Path] = []
    for path in build_dir.rglob("bench_*"):
        if not path.is_file():
            continue
        if not path.name.startswith("bench_"):
            continue
        if suffix:
            if path.suffix.lower() != suffix:
                continue
        elif path.suffix:
            continue
        candidates.append(path)

    # Keep one executable per benchmark name, preferring a Release path.
    selected: dict[str, Path] = {}
    for path in sorted(candidates, key=lambda p: (p.name.lower(), str(p).lower())):
        stem = path.stem.lower()
        previous = selected.get(stem)
        if previous is None:
            selected[stem] = path
        elif "release" in str(path).lower().split(os.sep) and "release" not in str(
            previous
        ).lower().split(os.sep):
            selected[stem] = path

    return sorted(selected.values(), key=lambda p: p.stem.lower())


def filter_terms(filters: Iterable[str]) -> list[str]:
    terms: list[str] = []
    for raw in filters:
        for part in raw.split(","):
            term = part.strip().lower()
            if term:
                terms.append(term)
    return terms


def get_gpu_name(root: Path) -> str:
    try:
        result = run_command(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            root,
            capture=True,
            timeout=10.0,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if result.returncode != 0:
        return ""
    for line in result.stdout.splitlines():
        name = line.strip()
        if name:
            return name
    return ""


def get_git_commit(root: Path) -> str:
    try:
        result = run_command(["git", "rev-parse", "HEAD"], root, capture=True, timeout=10.0)
    except (OSError, subprocess.SubprocessError):
        return ""
    if result.returncode != 0:
        return ""
    return result.stdout.strip()


def _strip_unit(value: str, unit: str) -> str:
    value = value.strip()
    if value.endswith(unit):
        return value[: -len(unit)].strip()
    return value


def _result_fields(fields: dict[str, str]) -> dict[str, str]:
    param = fields.get("param", "")
    if param == "-":
        param = ""
    return {
        "operation": fields.get("operation", ""),
        "variant": fields.get("variant", ""),
        "size": fields.get("size", ""),
        "param": param,
        "cpu_ms": _strip_unit(fields.get("cpu time", ""), "ms"),
        "gpu_ms": _strip_unit(fields.get("gpu time", ""), "ms"),
        "speedup": _strip_unit(fields.get("speedup", ""), "x"),
        "snr_db": _strip_unit(fields.get("snr", ""), "dB"),
        "max_error": fields.get("max error", ""),
        "status": fields.get("status", ""),
    }


def parse_benchmark_output(stdout: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        header = RESULT_HEADER_RE.match(line)
        if header:
            if current is not None:
                rows.append(_result_fields(current))
            current = {
                "operation": header.group(1).strip(),
                "variant": header.group(2).strip(),
            }
            continue

        if current is None:
            continue

        key, separator, value = line.partition(":")
        if not separator:
            continue
        current[key.strip().lower()] = value.strip()

    if current is not None:
        rows.append(_result_fields(current))
    if not rows:
        raise ValueError("benchmark stdout did not contain any result blocks")
    return rows


def build_benchmark_command(executable: Path, args: argparse.Namespace) -> list[str]:
    return [str(executable), *args.bench_arg]


def write_results(output: Path, rows: list[dict[str, str]], metadata: dict[str, str]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = BASE_FIELDS + META_FIELDS
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for base_row in rows:
            out_row = {field: base_row.get(field, "") for field in BASE_FIELDS}
            out_row.update(metadata)
            writer.writerow(out_row)


def _parse_metric(value: str) -> float | None:
    text = value.strip()
    if not text:
        return None
    if "=" in text:
        text = text.rsplit("=", 1)[1].strip()
    try:
        return float(text)
    except ValueError:
        return None


def _values_match(field: str, value_a: str, value_b: str, rtol: float, atol: float) -> bool:
    if value_a == value_b:
        return True
    if field in NUMERIC_FIELDS:
        number_a = _parse_metric(value_a)
        number_b = _parse_metric(value_b)
        if number_a is not None and number_b is not None:
            return math.isclose(number_a, number_b, rel_tol=rtol, abs_tol=atol)
    return False


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV header is missing in {path}")
        fieldnames = [name.strip() for name in reader.fieldnames]
        missing_keys = [field for field in KEY_FIELDS if field not in fieldnames]
        if missing_keys:
            raise ValueError(
                f"CSV {path} is missing key columns: {', '.join(missing_keys)}"
            )
        rows = [
            {key.strip(): (value or "") for key, value in row.items() if key is not None}
            for row in reader
            if row is not None and any((value or "") for value in row.values())
        ]
    return fieldnames, rows


def compare_csv(
    path_a: str | Path,
    path_b: str | Path,
    rtol: float = 0.0,
    atol: float = 0.0,
) -> list[str]:
    """Compare two benchmark result CSVs and return the combined CSV lines.

    Rows are matched by (operation, variant, size, param). Comparable fields keep
    the first value when they match; differing values are concatenated as
    ``valueA|valueB``. Non-comparable metadata fields are always concatenated in
    that form (for example ``dateA|dateB``).
    """
    fields_a, rows_a = _read_csv(Path(path_a))
    fields_b, rows_b = _read_csv(Path(path_b))

    fieldnames = list(fields_a)
    for field in fields_b:
        if field not in fieldnames:
            fieldnames.append(field)

    def row_key(row: dict[str, str]) -> tuple[str, ...]:
        return tuple(row.get(field, "") for field in KEY_FIELDS)

    dict_a = {row_key(row): row for row in rows_a}
    dict_b = {row_key(row): row for row in rows_b}
    keys = list(dict_a.keys())
    keys.extend(key for key in dict_b.keys() if key not in dict_a)

    comparison_rows: list[dict[str, str]] = []
    for key in keys:
        row_a = dict_a.get(key)
        row_b = dict_b.get(key)
        combined: dict[str, str] = {}
        for field in fieldnames:
            value_a = row_a.get(field, "") if row_a is not None else ""
            value_b = row_b.get(field, "") if row_b is not None else ""

            if field in KEY_FIELDS:
                combined[field] = value_a if row_a is not None else value_b
            elif row_a is None or row_b is None:
                combined[field] = f"{value_a}|{value_b}"
            elif field in META_FIELDS:
                combined[field] = f"{value_a}|{value_b}"
            elif _values_match(field, value_a, value_b, rtol, atol):
                combined[field] = value_a
            else:
                combined[field] = f"{value_a}|{value_b}"
        comparison_rows.append(combined)

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in comparison_rows:
        writer.writerow(row)
    return buffer.getvalue().splitlines()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = repo_root()

    if args.compare is not None:
        path_a = Path(args.compare[0]).resolve()
        path_b = Path(args.compare[1]).resolve()
        try:
            lines = compare_csv(path_a, path_b, rtol=args.rtol, atol=args.atol)
        except (OSError, ValueError) as exc:
            print(f"Failed to compare CSV files: {exc}", file=sys.stderr)
            return 1
        text = "\n".join(lines) + "\n"
        if args.compare_output is not None:
            output_path = Path(args.compare_output)
            if not output_path.is_absolute():
                output_path = (Path.cwd() / output_path).resolve()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(text, encoding="utf-8")
            print(f"Wrote comparison to {output_path}")
        else:
            sys.stdout.write(text)
        return 0

    if args.output is not None:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = (Path.cwd() / output_path).resolve()
    else:
        output_path = default_output_path(root)

    if args.build_dir is not None:
        build_dir = Path(args.build_dir)
        if not build_dir.is_absolute():
            build_dir = root / build_dir
        build_dir = build_dir.resolve()
    else:
        build_dir = (root / "build" / args.preset).resolve()

    if not configure_and_build(args, root, build_dir):
        return 1

    executables = discover_benchmarks(build_dir)
    terms = filter_terms(args.filter)
    if terms:
        executables = [
            exe for exe in executables if any(term in exe.stem.lower() for term in terms)
        ]
    if not executables:
        print(
            f"No benchmark executables found under {build_dir}"
            + (f" matching filter {args.filter!r}" if args.filter else "")
            + ".",
            file=sys.stderr,
        )
        return 1

    all_rows: list[dict[str, str]] = []
    failures: list[str] = []

    for exe in executables:
        cmd = build_benchmark_command(exe, args)
        print(f"Running {exe.name}: {' '.join(cmd)}", flush=True)
        try:
            completed = subprocess.run(
                cmd,
                cwd=str(root),
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=args.timeout,
            )
        except subprocess.TimeoutExpired:
            message = f"{exe.name}: timed out after {args.timeout:g} second(s)"
            print(message, file=sys.stderr)
            failures.append(message)
            continue
        except OSError as exc:
            message = f"{exe.name}: failed to launch ({exc})"
            print(message, file=sys.stderr)
            failures.append(message)
            continue

        rows: list[dict[str, str]] = []
        parse_error = None
        try:
            rows = parse_benchmark_output(completed.stdout)
        except ValueError as exc:
            parse_error = exc

        failed_row_count = sum(1 for row in rows if row.get("status") != "PASS")
        all_rows.extend(rows)

        if completed.returncode != 0:
            message = f"{exe.name}: exited with code {completed.returncode}"
            print(message, file=sys.stderr)
            failures.append(message)

        if parse_error is not None:
            message = f"{exe.name}: could not parse benchmark output ({parse_error})"
            print(message, file=sys.stderr)
            failures.append(message)
        elif failed_row_count:
            message = f"{exe.name}: {failed_row_count} result row(s) reported FAIL"
            print(message, file=sys.stderr)
            failures.append(message)

        if completed.stderr.strip():
            print(completed.stderr.rstrip(), file=sys.stderr)

        status_text = "OK" if completed.returncode == 0 and parse_error is None else "ERROR"
        print(
            f"  {status_text}: {len(rows)} row(s), {failed_row_count} failed row(s)",
            flush=True,
        )

    metadata = {
        "gpu_name": get_gpu_name(root),
        "date": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": get_git_commit(root),
    }

    write_results(output_path, all_rows, metadata)

    print(f"\nWrote {len(all_rows)} row(s) to {output_path}")
    if failures:
        print(f"Completed with {len(failures)} failure(s):")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print(f"All {len(executables)} benchmark executable(s) completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
