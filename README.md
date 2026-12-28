# RTDA: Robust Training with Data Augmentation

PyTorch implementation of **Robust Training with Data Augmentation for Medical Imaging Classification**, with the paper's medical imaging setup and an additional CIFAR-10/CIFAR-10-C benchmark.

**Paper**: [Robust Training with Data Augmentation for Medical Imaging Classification](https://arxiv.org/abs/2506.17133)
**Authors**: Josué Martínez-Martínez, Olivia Brown, Mostafa Karami, Sheida Nabavi
**Venue**: 9th International Workshop on Health Intelligence (W3PHIAI-25) @ AAAI 2025

---

## Method

RTDA combines adversarial training with data augmentation to achieve superior robustness against adversarial attacks while maintaining high clean accuracy and improved generalization under distribution shift.

**Loss function:**

`L = CE(f(x_adv), y) + λ * JSD(f(x_clean), f(x_aug), f(x_adv))`

where:
- `x_clean`: Clean images
- `x_aug`: AugMix-augmented images. For the medical datasets, the contrast shift is AugMix's only operation
- `x_adv`: Adversarial images generated via L2-PGD from **clean images**
- `λ = 12`: JSD weight (AugMix's default; the paper does not state its value)

**Key insight:**
- RTDA combines **adversarial training** (CE loss on adversarial examples) with **consistency regularization** (JSD loss between clean, augmented, and adversarial predictions)
- The adversarial examples are generated from clean images, NOT from augmented images
- This differs from standard adversarial training which only uses `CE(f(x_adv), y)` without consistency regularization

**Comparison with AugMix/RobustAugMix:**
- **AugMix**: `L = CE(f(x_clean), y) + λ * JSD(f(x_clean), f(x_aug1), f(x_aug2))`
  - No adversarial training
- **RobustAugMix**: `L = CE(f(x_clean), y) + λ * JSD(f(x_clean), f(x_aug), f(x_adv))`
  - CE on clean, adversarial only in JSD term
- **RTDA**: `L = CE(f(x_adv), y) + λ * JSD(f(x_clean), f(x_aug), f(x_adv))`
  - CE on adversarial ← **Key difference from RobustAugMix**

---

## Installation

```bash
cd rtda
python3.11 -m venv .venv && source .venv/bin/activate
make install
```

If `python3.11` is not on your PATH, use any Python >= 3.11:

```bash
python -m venv .venv && source .venv/bin/activate
make install
```

---

## Quick Start

### Smoke Test (CPU-friendly)

```bash
make smoke
```

Runs two RTDA training steps on CIFAR-10 with a small batch on the CPU.

### Medical datasets (paper setup)

Put the images in the layout described under [Dataset Setup](#dataset-setup), then:

```bash
make train CONFIG=experiments/configs/xray.yaml                                # RTDA
make train CONFIG=experiments/configs/xray.yaml TRAIN_FLAGS="--method advl"    # a baseline
make eval CONFIG=experiments/configs/xray.yaml                                 # latest checkpoint
```

`xray.yaml`, `mammogram.yaml` and `pocus.yaml` hold the paper's settings. `--method` selects any of
`vanilla`, `dataaug`, `adversarial`, `advl`, `augmix`, `robustaugmix` and `rtda`. When evaluating a
baseline, pass the same `--method` to `experiments/eval.py`.

### CIFAR-10

```bash
make train    # RTDA; same as make run-rtda
python experiments/train.py --config experiments/configs/rtda_cifar10.yaml --max-epochs 20
```

### Resume Training

```bash
python experiments/train.py \
  --config experiments/configs/rtda_cifar10.yaml \
  --resume results/<run_id>/checkpoint_last.pt \
  --max-epochs 120
```

Or with Make:

```bash
make resume CHECKPOINT=results/<run_id>/checkpoint_last.pt
```

### Evaluate

```bash
make eval
```

| | Medical datasets | CIFAR-10 |
|---|---|---|
| Clean accuracy and Brier score | yes | yes |
| PGD adversarial accuracy per epsilon | yes (20 steps) | yes (10 steps) |
| Accuracy and Brier score under contrast shift | yes | no |
| CIFAR-10-C accuracy (15 corruptions × 5 severities) | no | yes |

### Choose the JSD weight λ

```bash
make tune CONFIG=experiments/configs/xray.yaml
make tune CONFIG=experiments/configs/xray.yaml TUNE_FLAGS="--weights 6 12 24 --seeds 0 1 2"
```

Trains RTDA once per value and seed, and compares them on validation images. The test images are
never used, so the final test results stay unbiased. The score is the mean of clean accuracy,
adversarial accuracy at the training epsilon, and accuracy under contrast shift. Results are written
to `results/<dataset>/tuning/rtda/report.json`; set the value you choose as `train.jsd_weight`.

X-ray holds out a random 20% of `train/` while tuning. If you know which images belong to the same
patient, add a `val/` folder split by patient instead. POCUS and mammograms always need a `val/`
folder, split by video and by patient, because a random split would leak. A `val/` folder is never
used for training.

---

## Comparison Baselines

All six baselines from the paper are implemented: standard training (`vanilla`), `dataaug`,
adversarial training (`adversarial`), `advl`, `augmix` and `robustaugmix`. On CIFAR-10:

```bash
make run-vanilla        # Standard training
make run-adversarial    # PGD adversarial training
make run-augmix         # AugMix (Hendrycks et al.)
make run-robustaugmix   # RobustAugMix (Martínez-Martínez & Brown, 2022)
make run-rtda           # RTDA (this paper)
```

---

## Configuration

### Medical datasets

| | X-ray | Mammogram | POCUS |
|---|---|---|---|
| Classes | 3 | 2 | 3 |
| Image size | 225 × 225 | 1024 × 1024 | 255 × 255 |
| Model | ResNet18 | ResNet50 | ResNet18 |
| Epochs / batch size | 40 / 32 | 50 / 5 | 20 / 256 |
| Learning rate (SGD, momentum 0.9, weight decay 0.0005) | 0.01 | 0.01 | 0.01, ÷10 every 5 epochs |
| Training epsilon (L2-PGD, 7 steps) | 2 | 0.15 | 0.3 |
| Contrast shifts | high | high | high and low |
| Random rotation and shear (training) | yes | yes | yes |

The paper leaves some settings out, including λ, the contrast factors and the rotation range.
[docs/paper_alignment.md](docs/paper_alignment.md) lists the values assumed here. **The medical
results have not been reproduced with this code yet.**

### CIFAR-10

The paper reports no CIFAR-10 results; these defaults are this repository's own:

- **Model**: WRN-50-2 (Wide ResNet)
- **Training**: 100 epochs, SGD + Nesterov, cosine LR schedule
- **Preprocessing**: Random horizontal flip + random crop
- **Attack**: L2-PGD with `epsilon=1.0`, `num_steps=7`, `step_size=2.5*epsilon/7`
- **AugMix**: Follows Google AugMix with per-op sampled severity levels. `all_ops` is `false`
  because color, contrast, brightness and sharpness overlap with the CIFAR-10-C test corruptions.
  Checkpoints trained with `all_ops: true` are not comparable on CIFAR-10-C.

---

## Dataset Setup

### Medical datasets

The images are not distributed or downloaded by this repository. Obtain them from the sources the
paper cites, and arrange each dataset as:

```
data/<xray|mammogram|pocus>/
  train/<class name>/<images>
  test/<class name>/<images>
  val/<class name>/<images>     # optional, used only to choose λ
```

The paper uses 80% of each dataset for training and 20% for testing. Split POCUS by **video** and
mammograms by **patient**: putting frames from one video on both sides leaks test data.

### CIFAR-10

- **CIFAR-10**: Auto-downloaded by torchvision to `dataset.data_root`
- **CIFAR-10-C**: Should exist under `dataset.cifar10c_root` with files:
  - `gaussian_noise.npy`, `shot_noise.npy`, etc. (15 corruption types)
  - `labels.npy`

Download CIFAR-10-C from: https://zenodo.org/record/2535967

---

## Reproducibility

The repository provides complete reproducibility controls:
- Global seed control for Python, NumPy, and PyTorch RNGs
- Deterministic DataLoader seeding
- Training checkpoints include model, optimizer, scheduler, config, seed, and RNG state
- Strict resume policy prevents accidental config drift

### Reproduce All Methods

```bash
make reproduce                                                    # CIFAR-10
make reproduce REPRODUCE_CONFIG=experiments/configs/xray.yaml     # or mammogram.yaml, pocus.yaml
```

Trains and evaluates every method listed in the config's `reproduce` section, once per seed (five for
the medical datasets, as in the paper). The report's `status` compares RTDA's mean metrics with
`paper_targets`:

- `pass`: every metric is within `tolerance`
- `needs_review`: at least one is not
- `no_targets`: nothing to compare against, as for CIFAR-10

---

## Docker (CPU, Mac-friendly)

```bash
make docker-build
make docker-smoke
```

---

## Outputs

Training and evaluation produce:
- `results/<run_id>/metrics.json` - Training metrics per epoch
- `results/<run_id>/checkpoint_last.pt` - Latest checkpoint
- `results/<run_id>/eval_metrics.json` - Final evaluation results
- `results/<run_id>/cifar10c_per_corruption.csv` - Per-corruption accuracy (CIFAR-10)
- `results/<run_id>/contrast_shifts.csv` - Accuracy and Brier score per contrast shift (medical)
- `results/<run_id>/pgd_per_epsilon.csv` - Adversarial accuracy by epsilon
- `results/summary/reproduction_report.json` - Mean and standard deviation per method

Medical runs are written under `results/<dataset>/` instead of `results/`.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{martinez2025rtda,
  title={Robust Training with Data Augmentation for Medical Imaging Classification},
  author={Mart{\\'i}nez-Mart{\\'i}nez, Josu{\\'e} and Brown, Olivia and Karami, Mostafa and Nabavi, Sheida},
  booktitle={9th International Workshop on Health Intelligence (W3PHIAI-25) at AAAI},
  year={2025},
  url={https://arxiv.org/abs/2506.17133}
}
```

---

## Related Work

This repository also includes implementations of related methods:

**RobustAugMix** (Martínez-Martínez & Brown, NeurIPS 2022):
```bibtex
@inproceedings{martinez2022robustaugmix,
  title={RobustAugMix: Joint Optimization of Natural and Adversarial Robustness},
  author={Mart{\\'i}nez-Mart{\\'i}nez, Josu{\\'e} and Brown, Olivia},
  booktitle={ML Safety Workshop at NeurIPS},
  year={2022},
  url={https://openreview.net/forum?id=8MfPfECiFET}
}
```

**AugMix** (Hendrycks et al., ICLR 2020):
```bibtex
@inproceedings{hendrycks2020augmix,
  title={AugMix: A Simple Data Processing Method to Improve Robustness and Uncertainty},
  author={Hendrycks, Dan and Mu, Norman and Cubuk, Ekin D and Zoph, Barret and Gilmer, Justin and Lakshminarayanan, Balaji},
  booktitle={International Conference on Learning Representations},
  year={2020}
}
```

---

## License

MIT License - see LICENSE file for details
