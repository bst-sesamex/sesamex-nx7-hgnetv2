#!/usr/bin/env python3
"""Summarize a complete NX-7100-D032-L candidate matrix without publishing raw artifacts."""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import statistics
from pathlib import Path

from evaluate import PARALLELISM, SAMPLE_COUNT, TRIALS, read_json


VARIANTS = tuple(f"b{i}" for i in range(7))
STRATEGIES = ("static", "safe", "depthwise-only")


def candidate_keys():
    for variant in VARIANTS:
        for strategy in STRATEGIES if variant not in ("b4", "b6") else ("static",):
            yield variant, strategy


def finite(value, field):
    if not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"missing or invalid {field}")
    return value


def load_matrix(root):
    panel_id = None
    direct_ids = {}
    rows = []
    for variant, strategy in candidate_keys():
        path = root / f"{variant}-{strategy}" / "report.json"
        report = read_json(path)
        if report["board"]["runtime_status"] != "PASS" or report["panel_samples"] != SAMPLE_COUNT:
            raise ValueError(f"not a complete board run: {path}")
        ids = report["artifact_sha256"]
        current_panel = (ids["panel"], ids["inputs"])
        if panel_id is None:
            panel_id = current_panel
        if current_panel != panel_id:
            raise ValueError(f"fixed panel mismatch: {path}")
        if direct_ids.setdefault(variant, ids["onnx"]) != ids["onnx"]:
            raise ValueError(f"direct FP32 reference mismatch: {path}")
        accuracy = report["accuracy"]
        a = accuracy["aggregates"]
        relative = a["relative_l2_percent"]
        row = {
            "variant": variant, "candidate": strategy, "runtime": "PASS",
            "quality": accuracy["quality"]["status"],
            "mae_mean": finite(a["mae"]["mean"], "MAE"),
            "cosine_mean": a["cosine"]["mean"], "cosine_min": a["cosine"]["min"],
            "rel_l2_p95_percent": relative["p95"], "rel_l2_max_percent": relative["max"],
        }
        for k in ("cosine_mean", "cosine_min", "rel_l2_p95_percent", "rel_l2_max_percent"):
            if row[k] is not None or row["quality"] == "PASS":
                finite(row[k], k)
        if row["quality"] not in ("PASS", "FAIL"):
            raise ValueError(f"invalid quality status: {path}")
        trials = report["board"]["fps_trials"]
        expected = list(itertools.product(PARALLELISM, range(1, TRIALS + 1)))
        if sorted((x["parallel"], x["trial"]) for x in trials) != expected:
            raise ValueError(f"missing or duplicate benchmark trials: {path}")
        for p in PARALLELISM:
            for key in ("device_fps", "wall_fps"):
                fps = [finite(x[key], key) for x in trials if x["parallel"] == p]
                if min(fps) <= 0:
                    raise ValueError(f"nonpositive FPS: {path}")
                row[f"p{p}_{key}_median"] = statistics.median(fps)
        rows.append(row)
    for variant in VARIANTS:
        passing = [r for r in rows if r["variant"] == variant and r["quality"] == "PASS"]
        winner = min(passing, key=lambda r: (r["rel_l2_p95_percent"], r["rel_l2_max_percent"],
                                            -r["p4_wall_fps_median"])) if passing else None
        for row in rows:
            if row["variant"] == variant:
                row["diagnostic_selection"] = row is winner
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True, help="directory containing bN-CANDIDATE/report.json")
    parser.add_argument("--csv", type=Path, required=True, help="new summary CSV path")
    args = parser.parse_args()
    rows = load_matrix(args.reports)
    with args.csv.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
