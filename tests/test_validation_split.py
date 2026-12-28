import sys
from pathlib import Path

import pytest
import torch
import yaml
from helpers import CONFIG_DIR, medical_config, write_image_folder

from rtda.data.loaders import build_eval_loader, build_train_loader, holdout_indices
from rtda.utils.config import load_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from tune_jsd_weight import pick_best, score, tuning_config  # noqa: E402


def _files(loader) -> set[str]:
    base = loader.dataset.base
    if isinstance(base, torch.utils.data.Subset):
        return {base.dataset.samples[i][0] for i in base.indices}
    return {path for path, _ in base.samples}


def test_holdout_is_stratified_disjoint_and_complete():
    labels = [0] * 50 + [1] * 10 + [2] * 3
    train, val = holdout_indices(labels, 0.2)
    assert sorted(train + val) == list(range(63))
    assert [sum(labels[i] == k for i in val) for k in range(3)] == [10, 2, 1]
    assert holdout_indices(labels, 0.2) == (train, val)


def test_validation_images_come_from_train_only(tmp_path):
    write_image_folder(tmp_path, per_class=5)
    cfg = medical_config(tmp_path, "rtda")
    everything = _files(build_train_loader(cfg))  # No holdout unless asked for.
    assert len(everything) == 15

    cfg["dataset"]["val_fraction"] = 0.2
    train, val = _files(build_train_loader(cfg)), _files(build_eval_loader(cfg, "val"))
    assert (len(train), len(val)) == (12, 3)
    assert train | val == everything and not train & val

    cfg["system"]["seed"] = 7
    assert _files(build_eval_loader(cfg, "val")) == val


def test_val_folder_replaces_the_random_holdout(tmp_path):
    write_image_folder(tmp_path, per_class=5)
    write_image_folder(tmp_path, per_class=1, splits=("val",))
    cfg = medical_config(tmp_path, "rtda")
    cfg["dataset"]["val_fraction"] = 0.2
    assert len(_files(build_train_loader(cfg))) == 15
    assert {Path(f).parts[-3] for f in _files(build_eval_loader(cfg, "val"))} == {"val"}


def test_missing_validation_images_is_an_error(tmp_path):
    write_image_folder(tmp_path)
    with pytest.raises(ValueError, match="No validation images"):
        build_eval_loader(medical_config(tmp_path, "rtda"), "val")


@pytest.mark.parametrize(("name", "fraction"), [("xray", 0.2), ("mammogram", 0), ("pocus", 0)])
def test_tuning_config_changes_only_the_weight_and_evaluation(name, fraction):
    cfg = load_config(CONFIG_DIR / f"{name}.yaml")
    original = yaml.safe_dump(cfg)
    tuned = tuning_config(cfg, 6.0)
    assert yaml.safe_dump(cfg) == original
    assert tuned["train"] == {**cfg["train"], "jsd_weight": 6.0}
    # Only X-ray may use a random split; the others need one by patient or video.
    assert tuned["dataset"] == {**cfg["dataset"], "val_fraction": fraction}
    assert tuned["eval"]["adversarial_attack"]["epsilons"] == [cfg["attack"]["epsilon"]]


def test_score_weighs_clean_attack_and_shift_equally():
    summary = {
        "clean_accuracy": {"mean": 0.9},
        "pgd_adversarial_accuracy": {"mean": 0.6},
        "shift_accuracy/high": {"mean": 0.8},
        "shift_accuracy/low": {"mean": 0.4},
        "shift_brier/high": {"mean": 5.0},
    }
    assert score(summary) == pytest.approx((0.9 + 0.6 + 0.6) / 3)


def test_pick_best_warns_about_noise_and_edges():
    assert pick_best({1: 0.70, 6: 0.80, 12: 0.75}) == (6, [])
    best, notes = pick_best({1: 0.70, 6: 0.80, 12: 0.805})
    assert best == 12
    assert "noise" in notes[0] and "larger" in notes[1]
    assert "smaller" in pick_best({1: 0.9, 6: 0.8, 12: 0.7})[1][0]
