"""Compare values of the JSD weight (lambda) on validation images.

The test images are never used, so the final test results stay unbiased.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from reproduce import latest_run_dir, run, summarize_seeds

from rtda.data.loaders import build_eval_loader
from rtda.utils.config import load_config, validate_config
from rtda.utils.io import ensure_dir, write_json

METHODS_WITH_JSD = ("rtda", "robustaugmix", "augmix")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--method", choices=METHODS_WITH_JSD, default="rtda")
    p.add_argument("--weights", type=float, nargs="+", help="Override tune.jsd_weights.")
    p.add_argument("--seeds", type=int, nargs="+", help="Override tune.seeds.")
    return p.parse_args()


def tuning_config(cfg: dict, weight: float) -> dict:
    """The config for one candidate: same training, evaluated only at the training epsilon."""
    out = copy.deepcopy(cfg)
    out["train"]["jsd_weight"] = weight
    out["dataset"]["val_fraction"] = cfg["tune"].get("val_fraction", 0)
    if "attack" in cfg:
        out["eval"]["adversarial_attack"]["epsilons"] = [float(cfg["attack"]["epsilon"])]
    validate_config(out)
    return out


def score(summary: dict) -> float:
    """Mean of clean, adversarial and (averaged) contrast-shift accuracy."""
    shifts = [v["mean"] for name, v in summary.items() if name.startswith("shift_accuracy/")]
    parts = [summary["clean_accuracy"]["mean"], summary["pgd_adversarial_accuracy"]["mean"]]
    return statistics.mean(parts + ([statistics.mean(shifts)] if shifts else []))


def pick_best(scores: dict[float, float]) -> tuple[float, list[str]]:
    """Return the best weight, and notes on how far to trust that choice."""
    ranked = sorted(scores, key=scores.get, reverse=True)
    best = ranked[0]
    notes = []
    if len(ranked) > 1:
        gap = scores[best] - scores[ranked[1]]
        if gap < 0.01:
            notes.append(
                f"{best:g} beats {ranked[1]:g} by only {gap:.4f}, which can be noise. "
                "Compare them again with more --seeds."
            )
        if best in (min(scores), max(scores)):
            side = "smaller" if best == min(scores) else "larger"
            notes.append(f"{best:g} is at the edge of the tested range. Try {side} --weights too.")
    return best, notes


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    os.chdir(PROJECT_ROOT)  # Relative dataset paths are relative to the repository.
    cfg = load_config(config_path, method=args.method)
    if "tune" not in cfg:
        raise SystemExit(f"{config_path} has no tune section; see experiments/configs/xray.yaml")
    weights = sorted(set(args.weights or map(float, cfg["tune"]["jsd_weights"])))
    seeds = args.seeds or cfg["tune"]["seeds"]

    candidates = {weight: tuning_config(cfg, weight) for weight in weights}
    # Fail before training if there are no validation images.
    num_val = len(build_eval_loader(candidates[weights[0]], split="val").dataset)
    print(f"Comparing jsd_weight {weights} on {num_val} validation images")

    out_root = PROJECT_ROOT / cfg["output"].get("root", "results") / "tuning" / args.method
    summaries = {}
    for weight, candidate in candidates.items():
        run_root = ensure_dir(out_root / f"jsd_weight_{weight:g}")
        candidate_path = run_root / "config.yaml"
        candidate_path.write_text(yaml.safe_dump(candidate, sort_keys=False), encoding="utf-8")
        common = ["--config", str(candidate_path)]
        runs = []
        for seed in seeds:
            train_args = ["--seed", str(seed), "--output-dir", str(run_root)]
            run([sys.executable, "experiments/train.py", *common, *train_args])
            run_dir = latest_run_dir(run_root, args.method, seed)
            eval_args = ["--split", "val", "--checkpoint", str(run_dir / "model.pt")]
            run([sys.executable, "experiments/eval.py", *common, *eval_args])
            metrics_path = run_dir / "val" / "eval_metrics.json"
            runs.append(json.loads(metrics_path.read_text(encoding="utf-8")))
        summaries[weight] = summarize_seeds(runs)

    scores = {weight: score(summary) for weight, summary in summaries.items()}
    best, notes = pick_best(scores)
    write_json(
        out_root / "report.json",
        {
            "method": args.method,
            "seeds": seeds,
            "num_validation_images": num_val,
            "best_jsd_weight": best,
            "notes": notes,
            "scores": {f"{w:g}": s for w, s in scores.items()},
            "metrics": {f"{w:g}": s for w, s in summaries.items()},
        },
    )

    columns = ["clean_accuracy", "pgd_adversarial_accuracy", "clean_brier"]
    columns += [c for c in summaries[best] if c.startswith(("shift_accuracy/", "shift_brier/"))]
    print("\nValidation results (mean over seeds)")
    for weight, summary in summaries.items():
        print(f"jsd_weight={weight:g}  score={scores[weight]:.4f}")
        for name in columns:
            print(f"    {name}: {summary[name]['mean']:.4f}")
    print(f"Best: jsd_weight={best:g}. To use it, set train.jsd_weight in {config_path}")
    for note in notes:
        print(f"Note: {note}")
    print(f"Wrote {out_root / 'report.json'}")


if __name__ == "__main__":
    main()
