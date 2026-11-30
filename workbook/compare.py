"""Compare two workbook.bench JSON reports using their recorded GPU samples."""

import argparse
import json
from math import isfinite
from pathlib import Path

import numpy as np


def read_report(path):
    # json.loads accepts bytes and detects UTF-16 output from Windows PowerShell.
    report = json.loads(path.read_bytes())
    if not isinstance(report, dict) or report.get("schema_version") != 1:
        raise ValueError(f"{path}: expected a version 1 GPU benchmark report")
    for key in ("gpu", "timing", "implementation", "platform", "python"):
        if not isinstance(report.get(key), str) or not report[key]:
            raise ValueError(f"{path}: missing or invalid {key}")
    for key, minimum in (("sm", 1), ("seed", 0), ("samples", 1), ("warmup", 0)):
        if type(report.get(key)) is not int or report[key] < minimum:
            raise ValueError(f"{path}: invalid {key}")
    if not isinstance(report.get("results"), list) or not report["results"]:
        raise ValueError(f"{path}: no result rows")

    rows = {}
    for row in report["results"]:
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k]
                                                for k in ("experiment", "problem", "backend")):
            raise ValueError(f"{path}: invalid workload identifier")
        dims = row.get("dims")
        if not isinstance(dims, list) or not dims or not all(type(d) is int and d >= 0 for d in dims):
            raise ValueError(f"{path}: invalid dimensions")
        key = (row["experiment"], row["problem"], row["backend"], tuple(dims))
        if key in rows:
            raise ValueError(f"{path}: duplicate workload {key}")
        times = row.get("samples_us")
        if (not isinstance(times, list) or len(times) != report["samples"]
                or not all(type(t) in (int, float) and t > 0 and isfinite(t) for t in times)):
            raise ValueError(f"{path}: invalid samples for {key}")
        if type(row.get("elements")) is not int or row["elements"] <= 0:
            raise ValueError(f"{path}: invalid element count for {key}")
        rows[key] = (row["elements"], np.percentile(times, [10, 50, 90]).tolist())
    return report, rows


def compare_files(before, after):
    left, baseline = read_report(before)
    right, candidate = read_report(after)
    for field in ("gpu", "sm", "seed", "timing"):
        if left[field] != right[field]:
            raise ValueError(f"Different {field}: {left[field]} vs {right[field]}")
    if baseline.keys() != candidate.keys():
        missing = sorted(baseline.keys() - candidate.keys())
        added = sorted(candidate.keys() - baseline.keys())
        raise ValueError(f"Workload sets differ. Missing: {missing}. Added: {added}.")
    changes = []
    for key, (elements, old) in baseline.items():
        count, new = candidate[key]
        if count != elements:
            raise ValueError(f"Different element counts for {key}")
        changes.append({"experiment": key[0], "problem": key[1], "backend": key[2], "dims": key[3],
                        "before_us": old, "after_us": new, "change_pct": 100 * (new[1] - old[1]) / old[1],
                        "speedup": old[1] / new[1]})
    return left, right, changes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--fail-above", type=float, metavar="PERCENT",
                        help="exit 1 when any median latency increases beyond this percentage")
    args = parser.parse_args(argv)
    limit = args.fail_above
    if limit is not None and (not isfinite(limit) or limit < 0):
        parser.error("--fail-above needs a finite, nonnegative percentage")
    try:
        left, right, changes = compare_files(args.before, args.after)
    except (OSError, ValueError, OverflowError) as error:
        parser.exit(2, f"Benchmark comparison: {error}\n")
    print(f"{left['gpu']} (sm_{left['sm']}) | seed {left['seed']} | {left['timing']}")
    for label, report in (("Before", left), ("After", right)):
        print(f"{label}: {report['implementation']} | {report['platform']} Python {report['python']}"
              f" | {report['warmup']} warmups, {report['samples']} samples")
    print("workload / backend / dimensions   before us p50 [p10,p90]    after us p50 [p10,p90]    change   speedup")
    for row in changes:
        dims = "x".join(map(str, row["dims"]))
        label = f"{row['experiment']}/{row['backend']}/{dims}"
        old_lo, old, old_hi = row["before_us"]
        new_lo, new, new_hi = row["after_us"]
        print(f"{label:<33} {old:7.2f} [{old_lo:.2f},{old_hi:.2f}]"
              f"   {new:7.2f} [{new_lo:.2f},{new_hi:.2f}]   {row['change_pct']:+7.2f}%   {row['speedup']:.2f}x")
    return int(limit is not None and any(r["change_pct"] > limit for r in changes))


if __name__ == "__main__":
    raise SystemExit(main())
