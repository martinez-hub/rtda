# Alignment with the RTDA paper

What the medical configs take from [arXiv 2506.17133](https://arxiv.org/abs/2506.17133), and what
they have to assume. Replace the assumed values if you have the original experiment settings.

## Not stated in the paper

| Setting | Value used | Why |
|---|---|---|
| JSD weight λ (Eq. 6, 9, 10) | 12 | AugMix's default |
| λ for AdvL and DataAug (Eq. 3, 5) | 1 | Equal weighting |
| Contrast factors | 2.0 high, 0.4 low | Rough ratios of the distributions in Fig. 1 |
| AugMix width, depth, α | 3, random 1 to 3, 1 | AugMix's defaults |
| PGD norm | L2 | The paper calls p = 2 common but does not name the norm used |
| PGD step size | 2.5 × epsilon / steps | Common heuristic; same as the CIFAR-10 configs |
| PGD random start | yes | Same as the CIFAR-10 configs |
| SGD momentum, weight decay | 0, 0 | Only "SGD" and the learning rate are given |
| Weight initialization | random | Pretraining is not mentioned |
| Normalization | mean 0.5, std 0.5 | Not mentioned |

## Interpretation choices

- **Augmentation.** AugMix, RobustAugMix and RTDA use AugMix with the contrast shift, as confirmed by
  an author. The configs implement this as AugMix's chains and mixing with the contrast shift as the
  only operation (`augment.augmix_ops: contrast`). DataAug and evaluation apply the shift directly.
- **Training strength.** A chain can apply the shift up to three times, and the result is then mixed
  with the clean image, so training contrast is random. With these settings it averages about 2.75×
  (high) and 0.6× (low), against a fixed 2.0× and 0.4× at evaluation. With `augmix_depth: 1`, which
  applies the shift once per chain, the averages are about 1.5× and 0.7×.
- **Views per method.** Each contrast shift adds one view to the JSD term, following Section 5.3.
  AugMix draws two independent high-contrast views when that is the only shift, following Section 5.2.
- **Brier score.** Eq. 12 is binary. With three classes, squared errors are summed over the classes.
- **Five models per method.** Implemented as five seeds on one fixed split. The paper says "for
  cross-validation" without describing any folds.

## Paper targets

`reproduce.paper_targets` holds RTDA means read by eye from Figs. 2-4, because the paper has no
results tables. Treat them as approximate; `tolerance` is 0.05 for that reason.
