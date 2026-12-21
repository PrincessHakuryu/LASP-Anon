#!/usr/bin/env python3
"""Read-only validation of the ten fixed-geometry NequIP-OAM-L runs."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import re

import yaml

TEMPS = tuple(range(300, 901, 100))
REFERENCE = Path(__file__).with_name("nequip_article10.csv")


def digest(path):
    # Normalize CRLF checkouts just as Python text-mode input does.
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def number(text):
    x = float(str(text).replace("D", "E").replace("d", "e"))
    if not math.isfinite(x):
        raise ValueError(f"nonfinite number {text}")
    return x


def read_case(root, ref):
    name = ref["compound"]
    d = root / f"{name}-BTE"
    for path, key in [(root / name / "POSCAR", "poscar_sha256"), (d / "CONTROL", "control_sha256")]:
        if digest(path) != ref[key]:
            raise ValueError(f"{path.name} differs from the reference")
    data = yaml.safe_load((d / "NNP_BTE_REPORT.yaml").read_text())
    hs = data["harmonic_stability"]
    params = data["parameters"]
    expected = {"fc2_dim": [2, 2, 1], "fc3_dim": [2, 2, 1], "fc2_distance_A": 0.01,
                "fc3_cutoff": "-3", "qgrid": [12, 12, 12], "nac": False}
    if (data["workflow_status"] != "success" or data["relaxation"]["enabled"] is not False
            or hs["analysis_status"] != "ok" or hs["mesh"] != [12, 12, 12]
            or any(params[k] != v for k, v in expected.items())):
        raise ValueError("check the workflow, relaxation, IFC and mesh settings")
    fmin = number(hs["mesh_summary"]["min_frequency_THz"])
    label = hs["classification"]["label"]

    log = (d / "ShengBTE.run.log").read_text(errors="replace")
    if "normal exit" not in log:
        raise ValueError("no normal solver exit")
    # The solver also prints temperatures before the iteration loop.
    changes = {}
    temp = None
    for line in log.splitlines():
        match = re.search(r"Info:\s*Temperature\s*=\s*(\S+)", line)
        if match:
            temp = number(match[1])
        if "Relative change =" in line:
            changes.setdefault(temp, []).append(number(line.split("=")[-1]))
    kappa = {}
    for t in TEMPS:
        path = d / f"T{t}K" / "BTE.kappa_scalar"
        lines = path.read_text().strip().splitlines()
        if not lines:
            raise ValueError(f"empty {path}")
        step, value = lines[-1].split()
        history = changes.get(t, [])
        if not history or len(history) != int(step) or not 0 <= history[-1] < 1e-5:
            raise ValueError(f"{t} K: missing or unconverged iterations (check log)")
        kappa[t] = number(value)
    return fmin, label, kappa


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="directory of case/ and case-BTE/ pairs")
    p.add_argument("--reference-dir", type=Path, help="use raw archived runs instead of CSV values")
    p.add_argument("--rtol", type=number, default=0.01, help="relative tolerance for kappa")
    p.add_argument("--freq-atol", type=number, default=0.001, help="absolute tolerance in THz")
    p.add_argument("--details", action="store_true", help="print every temperature")
    args = p.parse_args()
    if min(args.rtol, args.freq_atol) < 0:
        p.error("tolerances must be nonnegative")
    with REFERENCE.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 10 or len({row["compound"] for row in rows}) != 10:
        p.error("expected ten distinct reference compounds")
    if args.reference_dir and args.root.resolve() == args.reference_dir.resolve():
        p.error("the reference directory and the test run must be different")

    cases = points = 0
    errors = []
    print(f"Reference: {args.reference_dir or REFERENCE}")
    print(f"kappa rtol={args.rtol:.3%}, frequency atol={args.freq_atol:g} THz")
    print("Compound      k300(ref)   k300(run)   max rel.err     df_min(THz)   result")
    for ref in rows:
        name = ref["compound"]
        try:
            if args.reference_dir:
                f0, label0, expected = read_case(args.reference_dir, ref)
            else:
                f0, label0 = number(ref["min_frequency_THz"]), ref["label"]
                expected = {t: number(ref[f"kappa_{t}K"]) for t in TEMPS}
            fmin, label, actual = read_case(args.root, ref)
            if any(x <= 0 for x in expected.values()):
                raise ValueError("expected positive reference conductivities")
            rel = {t: abs(actual[t] - expected[t]) / expected[t] for t in TEMPS}
            errors.extend((err, name, t) for t, err in rel.items())
            ok = label == label0 and abs(fmin - f0) <= args.freq_atol
            points += sum(err <= args.rtol for err in rel.values())
            passed = ok and max(rel.values()) <= args.rtol
            cases += passed
            print(f"{name:<12} {expected[300]:11.7f} {actual[300]:11.7f} "
                  f"{max(rel.values()):12.4%} {fmin-f0:+15.6g}   {'PASS' if passed else 'FAIL'}")
            if args.details or not ok:
                print(f"  f_min: ref={f0:g} ({label0}) run={fmin:g} ({label}) THz")
            for t, err in rel.items():
                if args.details or err > args.rtol:
                    print(f"  {t} K  ref={expected[t]:.10g}  run={actual[t]:.10g}  error={err:.5%}")
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
            print(f"{name:<12} FAIL: {exc}")
    print(f"Passed: {cases}/10 compounds, {points}/70 kappa values")
    if errors:
        error, name, t = max(errors)
        print(f"Largest relative error: {error:.5%} ({name}, {t} K)")
    return 0 if cases == 10 else 1


if __name__ == "__main__":
    raise SystemExit(main())
