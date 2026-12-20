#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated Regression Test Suite for LASP-Anon
=============================================

Verifies both Relaxation-Time Approximation (RTA) and damped-Pulay-mixing
converged (CONV) lattice thermal conductivity tensors against reference
baselines across representative cubic, layered, and strongly normal-scattering
crystals (Example-Si, Example-LiCoO2, and Example-BAs).

Usage
-----
1. Run regression verification against tests/reference_kappa.json (default):
       python3 tests/run_tests.py

   Custom MPI launcher / binary / OpenMP thread count:
       python3 tests/run_tests.py --exe ./ShengBTE --mpi "mpirun -np 1" --omp 8

2. Generate or update tests/reference_kappa.json (maintainer mode):
   - Harvest existing BTE.KappaTensorVsT_* outputs already present in
     tests/Example-*/input/ (runs binary automatically if missing):
       python3 tests/run_tests.py --generate-ref --reuse-existing

   - Force a fresh run of all test cases to build tests/reference_kappa.json:
       python3 tests/run_tests.py --generate-ref
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

DEFAULT_CASES = ["Example-Si", "Example-LiCoO2", "Example-BAs"]
INPUT_FILENAMES = [
    "CONTROL",
    "FORCE_CONSTANTS_2ND",
    "FORCE_CONSTANTS_3RD",
    "FORCE_CONSTANTS_4TH",
    "espresso.ifc2",
]


def spectral_norm_3x3(mat9: List[float]) -> float:
    """
    Compute the matrix spectral norm ||A||_2 (largest singular value) of a 3x3
    matrix stored as 9 floats in Fortran column-major order, matching twonorm3x3
    in src/misc.f90 without requiring external libraries.
    """
    try:
        import numpy as np  # type: ignore

        a = np.array(mat9, dtype=float).reshape((3, 3), order="F")
        return float(np.linalg.norm(a, ord=2))
    except ImportError:
        a = [[mat9[r + 3 * c] for c in range(3)] for r in range(3)]
        s = [
            [sum(a[k][i] * a[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)
        ]
        trace = s[0][0] + s[1][1] + s[2][2]
        if trace <= 0.0:
            return 0.0
        v = [1.0, 1.0, 1.0]
        eig = trace / 3.0
        for _ in range(60):
            w = [sum(s[i][j] * v[j] for j in range(3)) for i in range(3)]
            norm_w = math.sqrt(sum(x * x for x in w))
            if norm_w == 0.0:
                v = [1.0, 0.0, 0.0]
                w = [sum(s[i][j] * v[j] for j in range(3)) for i in range(3)]
                norm_w = math.sqrt(sum(x * x for x in w))
                if norm_w == 0.0:
                    return math.sqrt(max(s[0][0], s[1][1], s[2][2]))
            v = [x / norm_w for x in w]
            eig = sum(v[i] * sum(s[i][j] * v[j] for j in range(3)) for i in range(3))
        return math.sqrt(max(eig, 0.0))


def parse_kappa_file(filepath: Path, has_iter_col: bool = False) -> Dict[str, dict]:
    """
    Parse BTE.KappaTensorVsT_RTA or BTE.KappaTensorVsT_CONV.
    Each line: T (F7.1), 9 tensor components (9E14.5), [optional iter (I6)].
    """
    if not filepath.is_file():
        raise FileNotFoundError(f"Expected output file not found: {filepath}")

    records: Dict[str, dict] = {}
    with filepath.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 10:
                continue
            t_val = float(parts[0])
            t_key = f"{t_val:.1f}"
            tensor = [float(x) for x in parts[1:10]]
            entry: dict = {"T": t_val, "tensor": tensor}
            if has_iter_col and len(parts) >= 11:
                entry["iterations"] = int(parts[10])
            records[t_key] = entry

    if not records:
        raise ValueError(f"No valid conductivity rows parsed from {filepath}")
    return records


def locate_case_input_dir(repo_root: Path, case_name: str) -> Path:
    """Locate <case>/input or <case> under tests/ (with fallback to example/)."""
    candidates = [
        repo_root / "tests" / case_name / "input",
        repo_root / "tests" / case_name,
        repo_root / "example" / case_name / "input",
        repo_root / "example" / case_name,
    ]
    for p in candidates:
        if (p / "CONTROL").is_file():
            return p
    raise FileNotFoundError(
        f"Could not find CONTROL for '{case_name}' in tests/ or example/."
    )


def ensure_convergence_enabled(control_path: Path) -> None:
    """Ensure convergence=.TRUE. in the working copy CONTROL so both RTA and CONV run."""
    text = control_path.read_text(encoding="utf-8", errors="replace")
    if re.search(r"(?i)\bconvergence\s*=\s*\.false\.", text):
        text = re.sub(
            r"(?i)\bconvergence\s*=\s*\.false\.", "convergence=.TRUE.", text
        )
        control_path.write_text(encoding="utf-8", data=text)


def prepare_workdir(input_dir: Path, work_dir: Path) -> None:
    """Stage input files into an isolated working directory using symlinks for large IFCs."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    for fname in INPUT_FILENAMES:
        src = input_dir / fname
        if not src.is_file():
            continue
        dst = work_dir / fname
        if fname == "CONTROL":
            shutil.copy2(src, dst)
            ensure_convergence_enabled(dst)
        else:
            try:
                os.symlink(src.resolve(), dst)
            except OSError:
                shutil.copy2(src, dst)


def run_solver(
    exe_path: Path, mpi_cmd: str, omp_threads: int, work_dir: Path, timeout_s: int
) -> Tuple[float, Path]:
    """Execute LASP-Anon / ShengBTE inside work_dir and return elapsed wall time."""
    tokens = shlex.split(mpi_cmd) if mpi_cmd.strip() else []
    if tokens and shutil.which(tokens[0]) is None:
        print(
            f"  [WARN] '{tokens[0]}' not found in PATH; falling back to direct single-rank execution."
        )
        tokens = []
    cmd = tokens + [str(exe_path.resolve())]
    env = os.environ.copy()
    if omp_threads > 0:
        env["OMP_NUM_THREADS"] = str(omp_threads)

    log_path = work_dir / "run_test.log"
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.run(
            cmd,
            cwd=str(work_dir),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            timeout=timeout_s,
            check=False,
        )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = "\n".join(
            log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
        )
        raise RuntimeError(
            f"Solver exited with code {proc.returncode} in {work_dir}.\n"
            f"--- Last 25 lines of {log_path} ---\n{tail}"
        )
    return dt, log_path


def compare_tensors(
    measured: Dict[str, dict], reference: Dict[str, dict]
) -> Tuple[float, float]:
    """
    Return (max_rel_err, kappa_xx_300K) comparing measured vs reference tensors
    across all reference temperatures via matrix spectral norm ||dk||_2 / ||k_ref||_2.
    """
    max_rel = 0.0
    for t_key, ref_entry in reference.items():
        if t_key not in measured:
            raise KeyError(f"Missing temperature T = {t_key} K in solver output.")
        k_ref = ref_entry["tensor"]
        k_cur = measured[t_key]["tensor"]
        diff = [a - b for a, b in zip(k_cur, k_ref)]
        denom = max(spectral_norm_3x3(k_ref), 1e-30)
        rel = spectral_norm_3x3(diff) / denom
        if rel > max_rel:
            max_rel = rel

    k300 = measured.get("300.0", next(iter(measured.values())))["tensor"][0]
    return max_rel, k300


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    default_exe = repo_root / "ShengBTE"
    if not default_exe.is_file() and (repo_root / "LASP-Anon").is_file():
        default_exe = repo_root / "LASP-Anon"

    parser = argparse.ArgumentParser(
        description="Automated regression test runner for LASP-Anon."
    )
    parser.add_argument(
        "--exe",
        type=Path,
        default=default_exe,
        help="Path to compiled LASP-Anon / ShengBTE executable (default: ./ShengBTE).",
    )
    parser.add_argument(
        "--mpi",
        type=str,
        default=os.environ.get("LASP_ANON_MPI", "mpirun -np 1"),
        help='MPI launcher prefix (default: "mpirun -np 1"; pass "" for direct execution).',
    )
    parser.add_argument(
        "--omp",
        type=int,
        default=int(os.environ.get("OMP_NUM_THREADS", "8")),
        help="Number of OpenMP threads per rank (default: $OMP_NUM_THREADS or 8).",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1.0e-3,
        help="Maximum allowed relative spectral-norm error (default: 1e-3).",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=DEFAULT_CASES,
        help="Test cases to run (default: Example-Si Example-LiCoO2 Example-BAs).",
    )
    parser.add_argument(
        "--ref-file",
        type=Path,
        default=repo_root / "tests" / "reference_kappa.json",
        help="Path to reference baseline JSON (default: tests/reference_kappa.json).",
    )
    parser.add_argument(
        "--generate-ref",
        action="store_true",
        help="Generate/update tests/reference_kappa.json from solver outputs.",
    )
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="With --generate-ref, harvest existing BTE.KappaTensorVsT_* in input dirs if present.",
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help="Keep temporary working directories under tests/_work/ after passing.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=900,
        help="Per-case execution timeout in seconds (default: 900).",
    )
    args = parser.parse_args()

    work_root = repo_root / "tests" / "_work"

    # ---------------- Mode 1: Generate Reference Baseline JSON ----------------
    if args.generate_ref:
        ref_data: Dict[str, dict] = {}
        for case in args.cases:
            in_dir = locate_case_input_dir(repo_root, case)
            rta_existing = in_dir / "BTE.KappaTensorVsT_RTA"
            conv_existing = in_dir / "BTE.KappaTensorVsT_CONV"

            if args.reuse_existing and rta_existing.is_file() and conv_existing.is_file():
                print(f"[REF] Harvesting existing outputs from {in_dir}")
                out_dir = in_dir
            else:
                if not args.exe.is_file():
                    print(f"ERROR: Executable not found at {args.exe}", file=sys.stderr)
                    return 1
                out_dir = work_root / case
                prepare_workdir(in_dir, out_dir)
                print(f"[REF] Running {case} ...")
                dt, _ = run_solver(args.exe, args.mpi, args.omp, out_dir, args.timeout)
                print(f"      Finished {case} in {dt:.2f} s")

            ref_data[case] = {
                "RTA": parse_kappa_file(out_dir / "BTE.KappaTensorVsT_RTA", has_iter_col=False),
                "CONV": parse_kappa_file(out_dir / "BTE.KappaTensorVsT_CONV", has_iter_col=True),
            }

        args.ref_file.parent.mkdir(parents=True, exist_ok=True)
        args.ref_file.write_text(
            json.dumps(ref_data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"\nSaved reference baselines for {len(ref_data)} cases to {args.ref_file}")
        return 0

    # ---------------- Mode 2: Verify Against Reference JSON -------------------
    if not args.ref_file.is_file():
        print(
            f"ERROR: Reference baseline file not found: {args.ref_file}\n"
            f"Generate it first with: python3 tests/run_tests.py --generate-ref",
            file=sys.stderr,
        )
        return 1
    if not args.exe.is_file():
        print(
            f"ERROR: Compiled executable not found at {args.exe}\n"
            f"Build LASP-Anon first (cd src && make) or pass --exe /path/to/ShengBTE.",
            file=sys.stderr,
        )
        return 1

    ref_all = json.loads(args.ref_file.read_text(encoding="utf-8"))

    print("=" * 84)
    print(f"LASP-Anon Automated Regression Test Suite (rtol = {args.rtol:.2e})")
    print(f"Executable : {args.exe}")
    print(f"Launcher   : {args.mpi or '(direct)'} | OMP_NUM_THREADS = {args.omp}")
    print("=" * 84)
    print(
        f"{'Case':<16} {'Mode':<6} {'Temps':>5} {'Max Rel. Err':>14} "
        f"{'300K k_xx (W/mK)':>18} {'Time (s)':>10} {'Status':>10}"
    )
    print("-" * 84)

    all_passed = True
    passed_cases = 0

    for case in args.cases:
        if case not in ref_all:
            print(f"ERROR: Case '{case}' missing from {args.ref_file}", file=sys.stderr)
            all_passed = False
            continue

        in_dir = locate_case_input_dir(repo_root, case)
        case_work = work_root / case
        prepare_workdir(in_dir, case_work)

        try:
            dt, _ = run_solver(args.exe, args.mpi, args.omp, case_work, args.timeout)
            cur_rta = parse_kappa_file(
                case_work / "BTE.KappaTensorVsT_RTA", has_iter_col=False
            )
            cur_conv = parse_kappa_file(
                case_work / "BTE.KappaTensorVsT_CONV", has_iter_col=True
            )
        except Exception as exc:
            print(f"{case:<16} {'RUN':<6} {'--':>5} {'--':>14} {'--':>18} {'--':>10} {'[FAIL]':>10}")
            print(f"  -> {exc}", file=sys.stderr)
            all_passed = False
            continue

        case_ok = True
        for mode, cur_map in [("RTA", cur_rta), ("CONV", cur_conv)]:
            ref_map = ref_all[case][mode]
            try:
                max_rel, k300 = compare_tensors(cur_map, ref_map)
                ok = max_rel <= args.rtol
            except Exception as exc:
                print(f"  -> Comparison error in {case} ({mode}): {exc}", file=sys.stderr)
                max_rel, k300, ok = float("nan"), float("nan"), False

            status = "[PASS]" if ok else "[FAIL]"
            t_disp = f"{dt:.2f}" if mode == "RTA" else ""
            print(
                f"{case:<16} {mode:<6} {len(ref_map):>5d} {max_rel:>14.3e} "
                f"{k300:>18.4f} {t_disp:>10} {status:>10}"
            )
            if not ok:
                case_ok = False
                all_passed = False

        if case_ok:
            passed_cases += 1
            if not args.keep_work:
                shutil.rmtree(case_work, ignore_errors=True)

    if all_passed and not args.keep_work and work_root.exists():
        shutil.rmtree(work_root, ignore_errors=True)

    print("-" * 84)
    print(f"Summary: {passed_cases}/{len(args.cases)} test systems PASSED.")
    print("=" * 84)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
