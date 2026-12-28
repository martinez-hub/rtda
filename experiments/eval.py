from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from rtda.eval.evaluator import (
    evaluate_cifar10c,
    evaluate_clean,
    evaluate_contrast_shifts,
    evaluate_pgd,
)
from rtda.models.model import build_model
from rtda.utils.config import METHODS, load_config
from rtda.utils.device import resolve_device
from rtda.utils.io import ensure_dir, write_csv, write_json
from rtda.utils.seed import set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--method", choices=METHODS, default=None, help="Override train.method.")
    p.add_argument("--checkpoint", default=None)
    p.add_argument(
        "--split",
        choices=("test", "val"),
        default="test",
        help="val evaluates on validation images and writes to <run>/val/.",
    )
    return p.parse_args()


def _find_latest_checkpoint(results_root: Path) -> Path:
    candidates = sorted(results_root.glob("*/model.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No checkpoint found under {results_root}")
    return candidates[0]


def main():
    args = parse_args()
    cfg = load_config(args.config, method=args.method)
    set_seed(int(cfg["system"]["seed"]))
    device = resolve_device(cfg["system"].get("device"))

    results_root = Path(cfg["output"].get("root", "results"))
    ckpt_path = Path(args.checkpoint) if args.checkpoint else _find_latest_checkpoint(results_root)

    state = torch.load(ckpt_path, map_location="cpu")
    model = build_model(cfg)
    model.load_state_dict(state["model"])
    model.to(device)

    split = args.split
    eval_dir = ensure_dir(ckpt_path.parent / "val" if split == "val" else ckpt_path.parent)
    clean_acc, clean_brier = evaluate_clean(model, cfg, device, split)
    adv_rows = evaluate_pgd(model, cfg, device, split)
    write_csv(eval_dir / "pgd_per_epsilon.csv", adv_rows)
    adv_by_eps = {str(x["epsilon"]): x["accuracy"] for x in adv_rows}

    # Headline adversarial accuracy: at the training epsilon, else at 1.0, else the first.
    adv_eps = str(float(cfg.get("attack", {}).get("epsilon", 1.0)))
    if adv_eps not in adv_by_eps:
        adv_eps = str(adv_rows[0]["epsilon"])

    metrics = {
        "checkpoint": str(ckpt_path),
        "split": split,
        "clean_accuracy": clean_acc,
        "clean_brier": clean_brier,
        "pgd_epsilon": float(adv_eps),
        "pgd_adversarial_accuracy": adv_by_eps[adv_eps],
        "pgd_adversarial_accuracy_by_epsilon": adv_by_eps,
    }

    shift_rows = evaluate_contrast_shifts(model, cfg, device, split)
    if shift_rows:
        write_csv(eval_dir / "contrast_shifts.csv", shift_rows)
        metrics["shift_accuracy"] = {x["shift"]: x["accuracy"] for x in shift_rows}
        metrics["shift_brier"] = {x["shift"]: x["brier"] for x in shift_rows}

    # CIFAR-10-C is built from the test images, so it is no use for validation.
    if split == "test" and cfg["dataset"].get("name", "cifar10") == "cifar10":
        rows, metrics["cifar10c_mean_accuracy"] = evaluate_cifar10c(model, cfg, device)
        write_csv(eval_dir / "cifar10c_per_corruption.csv", rows)

    write_json(eval_dir / "eval_metrics.json", metrics)
    for name, value in metrics.items():
        print(f"{name}={value}")


if __name__ == "__main__":
    main()
