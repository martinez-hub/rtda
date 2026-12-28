import pytest
import yaml
from helpers import CONFIG_DIR

from rtda.augmentations.augmix import AugMix
from rtda.data.cifar import CIFAR10C_CORRUPTIONS
from rtda.utils.config import load_config

CONFIGS = sorted(CONFIG_DIR.glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_config_is_valid_and_avoids_test_corruptions(path):
    assert load_config(path)["augment"]["all_ops"] is False


def test_default_augmix_ops_exclude_cifar10c_corruptions():
    names = {op.__name__ for op in AugMix().augmentations}
    assert not names & {*CIFAR10C_CORRUPTIONS, "color", "sharpness"}


@pytest.mark.parametrize("name", ["reproduce", "xray", "mammogram", "pocus"])
def test_reproduce_configs_run_rtda_and_every_method_validates(name):
    path = CONFIG_DIR / f"{name}.yaml"
    methods = load_config(path)["reproduce"]["methods"]
    assert "rtda" in methods
    for method in methods:
        assert load_config(path, method=method)["train"]["method"] == method


def test_cifar_reproduce_matches_the_per_method_configs():
    for method in load_config(CONFIG_DIR / "reproduce.yaml")["reproduce"]["methods"]:
        combined = load_config(CONFIG_DIR / "reproduce.yaml", method=method)
        single = yaml.safe_load((CONFIG_DIR / f"{method}_cifar10.yaml").read_text())
        assert {key: combined[key] for key in single} == single


def test_smoke_config_exercises_rtda():
    assert load_config(CONFIG_DIR / "smoke.yaml")["train"]["method"] == "rtda"
