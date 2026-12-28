"""Each method's loss must match its equation in the paper."""

import copy

import pytest
import torch
import torch.nn.functional as F
from helpers import TinyNet, medical_config

from rtda.training import trainer
from rtda.utils.config import ADVERSARIAL_METHODS, METHODS


def _jsd(*logits):
    probs = [x.softmax(1) for x in logits]
    m = sum(probs) / len(probs)
    return sum((p * (p / m).log()).sum(1).mean() for p in probs) / len(probs)


@pytest.mark.parametrize("method", METHODS)
def test_loss_matches_paper(method, tmp_path, monkeypatch):
    torch.manual_seed(0)
    clean, high, low = (torch.rand(6, 3, 16, 16) for _ in range(3))
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    cfg = medical_config(tmp_path, method)
    cfg["train"].update(jsd_weight=5.0, advl_weight=0.7, dataaug_weight=0.3)
    model = TinyNet()
    reference = copy.deepcopy(model)

    attacks = []
    real_attack = trainer.pgd_l2_attack

    def spy(**kwargs):
        attacks.append((kwargs, real_attack(**kwargs)))
        return attacks[-1][1]

    monkeypatch.setattr(trainer, "pgd_l2_attack", spy)
    loss, _ = trainer.compute_loss(model, clean, [high, low], labels, cfg)

    assert len(attacks) == (method in ADVERSARIAL_METHODS)
    adv = None
    if attacks:
        kwargs, adv = attacks[0]
        assert torch.equal(kwargs["x_norm"], clean)  # Attacks start from clean images.
        assert (kwargs["epsilon"], kwargs["mean"]) == (0.3, [0.5, 0.5, 0.5])
    assert model.training

    def ce(x):
        return F.cross_entropy(reference(x), labels)

    f = reference
    expected = {
        "vanilla": lambda: ce(clean),
        "adversarial": lambda: ce(adv),
        "advl": lambda: ce(clean) + 0.7 * ce(adv),
        "dataaug": lambda: ce(clean) + 0.3 * (ce(high) + ce(low)) / 2,
        "augmix": lambda: ce(clean) + 5 * _jsd(f(clean), f(high), f(low)),
        "robustaugmix": lambda: ce(clean) + 5 * _jsd(f(clean), f(high), f(low), f(adv)),
        "rtda": lambda: ce(adv) + 5 * _jsd(f(clean), f(high), f(low), f(adv)),
    }[method]()
    assert loss.item() == pytest.approx(expected.item(), abs=1e-5)
