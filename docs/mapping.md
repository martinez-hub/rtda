# Mapping Notes

This repo uses a hybrid port strategy inspired by the Google AugMix reference implementation.

- AugMix op sampling and chain mixing: adapted into `src/rtda/augmentations/augmix.py`
- AugMix op-set and severity behavior verification: `docs/augmix_verification.md`
- CIFAR-10/CIFAR-10-C evaluation flow: implemented in `src/rtda/eval/evaluator.py`
- RTDA objective `CE(pgd_adv) + lambda * JSD(clean, views, pgd_adv)` and all baseline objectives: implemented in `src/rtda/training/trainer.py`
- L2-PGD adversarial example generation: implemented in `src/rtda/attacks/pgd.py`
- Baselines for user comparisons: `vanilla`, `dataaug`, `adversarial`, `advl`, `augmix`, `robustaugmix`
- Medical image folders and contrast shifts: `src/rtda/data/image_folder.py`, `src/rtda/data/views.py`; see `docs/paper_alignment.md`
- True resume training (optimizer/scheduler/RNG restoration): implemented in `experiments/train.py`
