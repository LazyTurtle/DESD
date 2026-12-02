# DESD

Training and evaluation code for the paper:

> J. Hueller, M. Vecchio, F. Antonelli. **Designing effective synthetic datasets for fruit detection in agriculture.** *Smart Agricultural Technology* 15 (2026) 102605. [doi:10.1016/j.atech.2026.102605](https://doi.org/10.1016/j.atech.2026.102605)

The paper benchmarks YOLO apple detectors trained on public real-world datasets, on procedurally generated synthetic datasets (SyntAC), and on mixes of the two. All models are tested on the same orchard test set.

This repository includes the changes made during peer review. The paper links to [FBK-OpenIoT/DESD](https://github.com/FBK-OpenIoT/DESD).

## Related publications

- **SyntAC dataset paper:** J. Hueller, M. Vecchio, F. Antonelli. *Synthetic Apple Collection (SyntAC): render-based synthetic datasets for apple detection.* Data in Brief 69 (2026) 113368. [doi:10.1016/j.dib.2026.113368](https://doi.org/10.1016/j.dib.2026.113368)
- **SyntAC data** (3 datasets, 11,520 images, YOLO format): [doi:10.5281/zenodo.18491763](https://doi.org/10.5281/zenodo.18491763)

## Experiments

`main.py` runs the whole pipeline. Each experiment has its own folder of training configs in `config/hyp/`.

| Experiment | Paper section | What it does | Configs |
|---|---|---|---|
| E1 | 4.2.1 | Baseline: train on each of 10 public apple datasets | `config/hyp/E1/` |
| E2a | 4.2.2 | Train only on synthetic data (SyntAC A, B, C), regular subsampling to 5 size tiers (3840 down to 240 images) | `config/hyp/E2/` |
| E2b | 4.2.2 | Same as E2a, with random subsampling repeated 5 times | `config/hyp/E2b/` |
| E3 | 4.2.3 | Real and synthetic mixed at a fixed 1:4 ratio (MinneApple + SyntAC), same size tiers | `config/hyp/E3/` |
| E4 | 4.2.4 | Real-to-synthetic ratio sweep (0–50% real) on 480-image sets: SyntAC C mixed with MinneApple, MetaFruit or APPLE MOTS | `config/hyp/E4/` |
| E5 | 4.2.5 | Bootstrap test of F1 differences between pairs of trained models | `bootstrap_f1.py` |

`main.py` also includes `CalculateNearDuplicates()`, which measures near-duplicate rates per dataset using perceptual hashing (pHash) and DINO embeddings.

Every training run uses 5-fold cross-validation. The default parameters are in `config/hyp/___base.yaml`.

## Repository layout

```
main.py            full pipeline (E1–E5 + near-duplicate analysis)
train.py           YOLO training: single run, k-fold, or repeated random subsets
evaluation.py      evaluate every model in a folder on a test set (val or test split)
bootstrap_f1.py    bootstrap confidence interval for the F1 difference between two sets of fold models
config/data.yaml   template dataset config (train/val/test file lists)
config/hyp/        training configs per experiment
utils/dataset/     subsampling and near-duplicate detection
utils/labels/      label statistics and box drawing
utils/plotting/    plots for labels and k-fold results
utils/training/    result aggregation, logging, data config helpers
```

## Requirements

Not pinned. The code uses:

- Python 3.13 or later
- `ultralytics` (a release that supports YOLO26) and `torch`
- `numpy`, `scipy`, `matplotlib`, `pyyaml`, `tqdm`, `pillow`, `opencv-python`
- for the near-duplicate analysis only: `imagehash`, `faiss`, `transformers`

## Data

No datasets are included.

- **Public datasets:** download them from their original sources (see the paper for the list and references).
- **SyntAC:** download from [Zenodo](https://doi.org/10.5281/zenodo.18491763).
- **OpenIoT test set:** the test set used in the paper is not publicly available. To run the pipeline, use your own YOLO-format test set.

## Running

The scripts were written for one machine and are not plug-and-play. Before running:

1. **Paths.** Dataset paths are hard-coded at the top of `main.py` and in the `data:` field of each config in `config/hyp/`. Change them to match where your data is. The paths are Windows-style (`\`). On Linux or macOS, change the separators too.
2. **Dataset mixing is a manual step.** In E3 and E4, `main.py` creates the subsampled real and synthetic sets and then stops (`return`). You need to merge each real subset with its synthetic subset yourself, then remove the `return` and run the training part.
3. **Automatic shutdown.** When `main.py` finishes, it **shuts down the computer** after a 60-second countdown (press Enter to cancel). Remove the last two lines of `main.py` if you don't want this.

Individual scripts can be run on their own:

```bash
# train one config with 5-fold cross-validation
python train.py config/hyp/E1/minne_apple.yaml --folds 5

# evaluate all fold models in a folder on the test split
python evaluation.py path/to/fold_models path/to/test/data.yaml path/to/output --only-best --split test

# bootstrap the F1 difference between two sets of fold models
python bootstrap_f1.py path/to/models_A path/to/models_B path/to/test_set --conf 0.5 --seed 0 --output path/to/output
```

Run `python <script>.py --help` for all options.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{hueller2026designing,
  title    = {Designing effective synthetic datasets for fruit detection in agriculture},
  author   = {Hueller, Jhonny and Vecchio, Massimo and Antonelli, Fabio},
  journal  = {Smart Agricultural Technology},
  volume   = {15},
  pages    = {102605},
  year     = {2026},
  issn     = {2772-3755},
  doi      = {10.1016/j.atech.2026.102605},
  url      = {https://www.sciencedirect.com/science/article/pii/S2772375526008300},
  keywords = {Agricultural computer vision, Synthetic dataset, Object detection, Apple detection, Deep learning, YOLO}
}
```

If you use the SyntAC data, please also cite:

```bibtex
@article{hueller2026syntac,
  title   = {Synthetic Apple Collection ({SyntAC}): render-based synthetic datasets for apple detection},
  author  = {Hueller, Jhonny and Vecchio, Massimo and Antonelli, Fabio},
  journal = {Data in Brief},
  volume  = {69},
  pages   = {113368},
  year    = {2026},
  issn    = {2352-3409},
  doi     = {10.1016/j.dib.2026.113368},
  url     = {https://www.sciencedirect.com/science/article/pii/S2352340926009145}
}
```

## License

[AGPL-3.0](LICENSE)
