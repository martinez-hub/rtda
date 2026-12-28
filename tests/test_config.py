import pytest

from rtda.utils.config import ADVERSARIAL_METHODS, ConfigError, validate_config


def test_validate_config_accepts_valid():
    cfg = {
        "model": {"name": "wrn50_2"},
        "dataset": {"data_root": "./data", "cifar10c_root": "./data/CIFAR-10-C"},
        "train": {"method": "vanilla", "batch_size": 32, "epochs": 1, "max_steps": 0},
        "augment": {"severity": 3},
        "system": {"num_workers": 0},
        "output": {"root": "results"},
    }
    validate_config(cfg)


def test_validate_config_rejects_method():
    cfg = {
        "model": {"name": "wrn50_2"},
        "dataset": {"data_root": "./data", "cifar10c_root": "./data/CIFAR-10-C"},
        "train": {"method": "bad", "batch_size": 32, "epochs": 1, "max_steps": 0},
        "augment": {"severity": 3},
        "system": {"num_workers": 0},
        "output": {"root": "results"},
    }
    try:
        validate_config(cfg)
        assert False, "expected error"
    except ConfigError:
        assert True


@pytest.mark.parametrize("method", sorted(ADVERSARIAL_METHODS))
@pytest.mark.parametrize(
    "attack",
    [None, {"epsilon": -1.0, "step_size": 0.5, "num_steps": 7, "pixel_scale": 255.0}],
    ids=["missing", "negative"],
)
def test_validate_config_rejects_invalid_attack(method, attack):
    cfg = {
        "model": {"name": "wrn50_2"},
        "dataset": {"data_root": "./data", "cifar10c_root": "./data/CIFAR-10-C"},
        "train": {"method": method, "batch_size": 32, "epochs": 1, "max_steps": 0},
        "augment": {"severity": 3},
        "attack": attack,
        "system": {"num_workers": 0},
        "output": {"root": "results"},
    }
    with pytest.raises(ConfigError, match="attack"):
        validate_config(cfg)


def test_validate_config_rejects_rotation_for_cifar():
    cfg = {
        "dataset": {"name": "cifar10"},
        "train": {"method": "vanilla", "batch_size": 32, "epochs": 1},
        "augment": {"severity": 3, "rotate_degrees": 9},
        "system": {"num_workers": 0},
        "output": {"root": "results"},
    }
    with pytest.raises(ConfigError, match="image_folder"):
        validate_config(cfg)


def test_validate_config_accepts_adversarial_with_attack():
    cfg = {
        "model": {"name": "wrn50_2"},
        "dataset": {"data_root": "./data", "cifar10c_root": "./data/CIFAR-10-C"},
        "train": {"method": "adversarial", "batch_size": 32, "epochs": 1, "max_steps": 0},
        "augment": {"severity": 3},
        "attack": {"epsilon": 1.0, "step_size": 0.3, "num_steps": 7, "pixel_scale": 1.0},
        "system": {"num_workers": 0},
        "output": {"root": "results"},
    }
    validate_config(cfg)


def test_validate_config_rejects_invalid_eval_attack():
    cfg = {
        "model": {"name": "wrn50_2"},
        "dataset": {"data_root": "./data", "cifar10c_root": "./data/CIFAR-10-C"},
        "train": {"method": "vanilla", "batch_size": 32, "epochs": 1, "max_steps": 0},
        "augment": {"severity": 3},
        "eval": {"adversarial_attack": {"epsilons": [1.0], "num_steps": 10, "step_size_mode": "bad"}},
        "system": {"num_workers": 0},
        "output": {"root": "results"},
    }
    try:
        validate_config(cfg)
        assert False, "expected error"
    except ConfigError:
        assert True
