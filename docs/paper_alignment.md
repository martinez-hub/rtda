# Alignment with the RTDA paper

What the medical configs take from [arXiv 2506.17133](https://arxiv.org/abs/2506.17133), and what
they have to assume. Replace the assumed values if you have the original experiment settings.

## Confirmed by an author, not in the paper

- AugMix's only operation was the contrast shift, and each chain applied it up to three times.
- Rotation and shear were applied outside AugMix, to the training images of every method.
- SGD used momentum and weight decay.
- Models were trained from scratch, without pretrained weights.

## Not stated in the paper

| Setting | Value used | Why |
|---|---|---|
| JSD weight λ (Eq. 6, 9, 10) | 12 | AugMix's default; `make tune` compares other values on validation images |
| λ for AdvL and DataAug (Eq. 3, 5) | 1 | Equal weighting |
| Contrast factors | 2.0 high, 0.4 low | Rough ratios of the distributions in Fig. 1 |
| Rotation and shear ranges | ±9°, ±5° | AugMix's ranges at severity 3 |
| AugMix width, α | 3, 1 | AugMix's defaults |
| PGD norm | L2 | The paper calls p = 2 common but does not name the norm used |
| PGD step size | 2.5 × epsilon / steps | Common heuristic; same as the CIFAR-10 configs |
| PGD random start | yes | Same as the CIFAR-10 configs |
| SGD momentum value | 0.9, not Nesterov | The usual value |
| SGD weight decay value | 0.0005 | Same as the CIFAR-10 configs |
| Normalization | mean 0.5, std 0.5 | Not mentioned |

## Interpretation choices

- **Augmentation.** AugMix, RobustAugMix and RTDA run AugMix's chains and mixing with the contrast
  shift as the only operation (`augment.augmix_ops: contrast`). DataAug and evaluation apply the shift
  directly. The clean, augmented and adversarial versions of an image share one rotation and shear.
- **Training strength.** A chain can apply the shift up to three times, and the result is then mixed
  with the clean image, so training contrast is random. With these settings it averages about 2.75×
  (high) and 0.6× (low), against a fixed 2.0× and 0.4× at evaluation.
- **Views per method.** Each contrast shift adds one view to the JSD term, following Section 5.3.
  AugMix draws two independent high-contrast views when that is the only shift, following Section 5.2.
- **Brier score.** Eq. 12 is binary. With three classes, squared errors are summed over the classes.
- **Five models per method.** Implemented as five seeds on one fixed split. The paper says "for
  cross-validation" without describing any folds.

## Paper targets

`reproduce.paper_targets` holds RTDA means read by eye from Figs. 2-4, because the paper has no
results tables. Treat them as approximate; `tolerance` is 0.05 for that reason.
