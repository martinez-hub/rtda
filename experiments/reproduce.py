"""Train and evaluate every method in a config, then compare RTDA with the paper."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rtda.utils.config import load_config
from rtda.utils.io import ensure_dir, write_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    return p.parse_args()


def run(cmd: list[str]):
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)


def latest_run_dir(results_root: Path, method: str, seed: int) -> Path:
    run_dirs = [p.parent for p in results_root.glob(f"{method}_seed{seed}_*/model.pt")]
    if not run_dirs:
        raise FileNotFoundError(f"No {method} seed {seed} run with model.pt under {results_root}")
    return max(run_dirs, key=lambda p: (p / "model.pt").stat().st_mtime)


def flatten_metrics(metrics: dict, prefix: str = "") -> dict[str, float]:
    """Flatten numeric metrics to names such as "shift_brier/high_contrast"."""
    flat: dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, dict):
            flat.update(flatten_metrics(value, f"{prefix}{key}/"))
        elif isinstance(value, (int, float)):
            flat[f"{prefix}{key}"] = float(value)
    return flat


def summarize_seeds(runs: list[dict]) -> dict[str, dict[str, float]]:
    flat = [flatten_metrics(r) for r in runs]
    return {
        name: {
            "mean": statistics.mean(r[name] for r in flat),
            "std": statistics.stdev(r[name] for r in flat) if len(flat) > 1 else 0.0,
        }
        for name in flat[0]
    }


def compare_to_targets(summary: dict, targets: dict, tolerance: float) -> tuple[dict, str]:
    """Compare mean metrics with paper targets, both as fractions in [0, 1]."""
    comparisons = {}
    for name, target in targets.items():
        actual = summary.get(name, {}).get("mean")
        comparisons[name] = {
            "target": target,
            "actual": actual,
            "delta": None if actual is None else actual - target,
            "pass": actual is not None and abs(actual - target) <= tolerance,
        }
    if not comparisons:
        return comparisons, "no_targets"
    return comparisons, "pass" if all(x["pass"] for x in comparisons.values()) else "needs_review"


def main():
    config_path = str(Path(parse_args().config).resolve())
    cfg = load_config(config_path)
    settings = cfg["reproduce"]
    methods = settings["methods"]
    seeds = settings.get("seeds", [cfg["system"]["seed"]])
    tolerance = float(settings["tolerance"])
    targets = settings.get("paper_targets") or {}
    for method in methods:
        load_config(config_path, method=method)  # Fail before training, not halfway through.

    results_root = PROJECT_ROOT / cfg["output"].get("root", "results")
    common = ["--config", config_path]

    summaries = {}
    for method in methods:
        runs = []
        for seed in seeds:
            train_args = ["--method", method, "--seed", str(seed), "--output-dir", str(results_root)]
            run([sys.executable, "experiments/train.py", *common, *train_args])
            run_dir = latest_run_dir(results_root, method, seed)
            eval_args = ["--method", method, "--checkpoint", str(run_dir / "model.pt")]
            run([sys.executable, "experiments/eval.py", *common, *eval_args])
            runs.append(json.loads((run_dir / "eval_metrics.json").read_text(encoding="utf-8")))
        summaries[method] = summarize_seeds(runs)

    comparisons, status = compare_to_targets(summaries.get("rtda", {}), targets, tolerance)
    report_path = ensure_dir(results_root / "summary") / "reproduction_report.json"
    write_json(
        report_path,
        {
            "methods": methods,
            "seeds": seeds,
            "tolerance": tolerance,
            "method_metrics": summaries,
            "rtda_vs_paper": comparisons,
            "status": status,
            "results_root": str(results_root),
        },
    )
    print(f"Status: {status}")
    print(f"Wrote summary: {report_path}")


if __name__ == "__main__":
    main()
