import pytest
import torch
from helpers import TinyNet, medical_config, write_image_folder

from rtda.attacks.pgd import pgd_l2_attack
from rtda.data.loaders import build_test_loader, build_train_loader
from rtda.eval.evaluator import evaluate_clean, evaluate_contrast_shifts, evaluate_pgd
from rtda.eval.metrics import brier_scores
from rtda.training.trainer import train_one_epoch
from rtda.utils.config import METHODS, validate_config


@pytest.mark.parametrize("method", METHODS)
def test_train_and_evaluate(method, tmp_path):
    write_image_folder(tmp_path)
    cfg = medical_config(tmp_path, method)
    validate_config(cfg)
    model = TinyNet()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    device = torch.device("cpu")

    metrics = train_one_epoch(model, build_train_loader(cfg), optimizer, device, cfg)
    assert metrics.train_loss > 0

    accuracy, brier = evaluate_clean(model, cfg, device)
    assert 0 <= accuracy <= 1 and 0 <= brier <= 2
    assert [r["shift"] for r in evaluate_contrast_shifts(model, cfg, device)] == [
        "high_contrast",
        "low_contrast",
    ]
    assert [r["epsilon"] for r in evaluate_pgd(model, cfg, device)] == [0.3]


@pytest.mark.parametrize(
    ("method", "shifts", "num_views"),
    [
        ("vanilla", {"high": 2.0}, 0),
        ("advl", {"high": 2.0}, 0),
        ("dataaug", {"high": 2.0}, 1),
        ("augmix", {"high": 2.0}, 2),  # Eq. 6 uses two augmented samples.
        ("rtda", {"high": 2.0}, 1),
        ("augmix", {"high": 2.0, "low": 0.4}, 2),
        ("rtda", {"high": 2.0, "low": 0.4}, 2),  # One extra JSD view per shift (Section 5.3).
    ],
)
def test_views_per_method(method, shifts, num_views, tmp_path):
    write_image_folder(tmp_path)
    batch = next(iter(build_train_loader(medical_config(tmp_path, method, shifts))))
    assert len(batch) == num_views + 2
    assert all(view.shape == (6, 3, 32, 32) for view in batch[:-1])


def test_contrast_shift_changes_spread_only(tmp_path):
    write_image_folder(tmp_path)
    cfg = medical_config(tmp_path, "vanilla")
    base, high, low = (next(iter(build_test_loader(cfg, c)))[0] for c in (None, 1.5, 0.4))
    assert high.std() / base.std() == pytest.approx(1.5, abs=0.05)
    assert low.std() / base.std() == pytest.approx(0.4, abs=0.05)
    assert high.mean().item() == pytest.approx(base.mean().item(), abs=0.02)


def test_wrong_class_count_is_rejected(tmp_path):
    write_image_folder(tmp_path, classes=("a", "b"))
    with pytest.raises(ValueError, match="num_classes"):
        build_train_loader(medical_config(tmp_path, "vanilla"))


def test_pgd_respects_dataset_normalization():
    torch.manual_seed(0)
    mean, std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
    pixels = torch.rand(4, 3, 16, 16)
    model = TinyNet().eval()
    adv = pgd_l2_attack(
        model, (pixels - 0.5) / 0.5, torch.tensor([0, 1, 2, 0]), 0.3, 0.1, 5, mean=mean, std=std
    )
    adv_pixels = adv * 0.5 + 0.5
    assert adv_pixels.min() >= -1e-6 and adv_pixels.max() <= 1 + 1e-6
    assert (adv_pixels - pixels).flatten(1).norm(dim=1).max() <= 0.3 + 1e-4


def test_brier_scores():
    binary = brier_scores(torch.tensor([[0.2, 0.8], [0.4, 0.6]]), torch.tensor([1, 0]))
    assert binary.tolist() == pytest.approx([0.04, 0.36])
    multi = brier_scores(torch.tensor([[0.5, 0.3, 0.2]]), torch.tensor([0]))
    assert multi.tolist() == pytest.approx([0.25 + 0.09 + 0.04])
