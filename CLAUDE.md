# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research code for **AdaGauss+**, an Exemplar-Free Class-Incremental Learning (EFCIL) method. It is built on the FACIL framework (`src/main_incremental.py` plus the pluggable `src/approach/`, `src/datasets/` and `src/loggers/` packages). The method lives almost entirely in `src/approach/ada_gauss.py`. The other approaches (FACIL baselines like lwf/ewc/icarl, plus EFCIL baselines seed/sdc/camp/legacy) are reference code you'll rarely touch. The paper manuscript `NCAA_D_25_03276R1.pdf` may be in the repo root (untracked). The run scripts follow its Sec. 4.1 hyperparameters.

AdaGauss+ is `--approach ada_gauss` with `--adapter attention`, `--gamma-supcon > 0` and `--gamma-sep > 0`. The plain AdaGauss baseline is the same approach with `--adapter mlp --gamma-supcon 0 --gamma-sep 0`.

## Commands

Training runs on a CUDA machine. `torch` isn't installed in the local macOS Python. There is no `requirements.txt` (the README mentions one that doesn't exist). Dependencies inferred from imports: torch, torchvision, torchmetrics, numpy, scipy, pandas, matplotlib, Pillow, plus wandb and tensorboard if you use those loggers. The README targets Python 3.8.

```bash
# Paper runs: execute from the repo root. Scripts live in per-dataset subdirs
# (the README's scripts/cifar-10x10.sh paths are stale).
bash scripts/cifar100/cifar-10x10.sh
SEEDS="0 1 2" GPU=1 bash scripts/tiny/tiny-20x10.sh   # SEEDS is a space-separated list

# Direct invocation. The approach's own flags come after the general ones.
python src/main_incremental.py --approach ada_gauss --datasets cifar100_icarl \
  --num-tasks 10 --nc-first-task 10 --nepochs 200 --use-test-as-val ... --exp-name myrun
# For a quick iteration, use a small --nepochs and/or --stop-at-task N.

# Tests: must run from src/. They cover FACIL baselines on MNIST/LeNet only; nothing tests ada_gauss.
cd src && py.test -s tests/
cd src && py.test -s tests/test_finetuning.py::test_finetuning_without_exemplars
cd src && py.test -n 5 tests/   # pytest-xdist; run one test serially first so MNIST downloads only once
```

There is no lint or format configuration.

## Paths are relative to the working directory

Nothing is anchored to the repo. When you run from the repo root, as the scripts do:
- datasets: `../data/<name>` (`_BASE_DATA_PATH` in `src/datasets/dataset_config.py`)
- results: `../results/<dataset>_<approach>_<exp-name>/` (`--results-path`). `MultiLogger` only warns if this directory exists, then writes into it.
- the pretrained ResNet-18 for `--pretrained-net` is loaded from `../resnet18-f37072fd.pth`, and the ViT (`--nnet vit`) from `./dino_deitsmall16_pretrain.pth`.

The tests `chdir` into `src/` and download MNIST to `<repo>/data`.

## Architecture

**Argument flow (`main_incremental.py`).** General args are parsed first. Then come `Appr.extra_parser()`, the exemplar-dataset parser and the gridsearch parser. Finally `assert len(extra_args) == 0` runs, so any flag that no parser defines crashes at startup with "Unused args". `--approach X` imports `src/approach/X.py` and uses its `Appr` class, which must subclass `Inc_Learning_Appr`. `approach.__all__` is built from every top-level `.py` file in that directory, so adding a file there registers a new approach.

**Task loop.** For each task `t`, main calls `appr.train(t, ...)` and then `appr.eval(u, loader)` for every task `u <= t`. Results fill the `acc_taw` / `acc_tag` / forgetting matrices. TAg (task-agnostic) is the class-incremental metric. `utils.print_summary` prints the final tables and "Average incremental" at the end of stdout. Per-task result files are described in `src/loggers/README.md`.

**AdaGauss (`ada_gauss.py`) bypasses much of FACIL:**
- It ignores the `LLL_Net` that main builds from `--network`. It creates its own backbone from `src/approach/models/` via `--nnet` (`resnet18` by default, or `resnet32` / `vit`) with feature dimension `--S`. So `--network`, main's `--pretrained` and `src/networks/` have no effect on it. Use `--pretrained-net` and `--use-224` instead.
- It hard-codes SGD with momentum 0.9 and gradient clipping at 1, ignoring `--momentum` and `--clipping`. It uses MultiStepLR at 30/60/90% of `--nepochs`, and multiplies the LR by 0.1 for `t > 0` unless the backbone is pretrained.
- It stores no exemplars. Each class is a Gaussian kept in `self.means`, `self.covs` and `self.covs_raw` (unshrunk), indexed by absolute class id. Per-task class ranges are in `self.task_offset`.

Per-task pipeline in `train_loop`:
1. Snapshot `old_model`.
2. `train_backbone`. The loss is the criterion (`--criterion`, from `approach/criterions/`) plus projected distillation through a distiller MLP (`--lamb`) plus the anti-collapse loss `loss_ac` (`--alpha`, Cholesky-diagonal based). For `t > 0` only, two AdaGauss+ terms are added:
   - **separation loss** (`compute_separation_loss`, `--gamma-sep` / `--sep-margin`): a pooled-Mahalanobis hinge between class means. Its running stats reset every epoch, and old classes act as frozen anchors.
   - **SupCon** (`supcon_loss`, `--gamma-supcon` / `--supcon-tau`): pseudo-prototypes are sampled per batch from the stored Gaussians, `--samples-per-class` per old class.

   On task 0, `--rotation` turns each class into 4 rotation classes and divides the batch size by 4. Validation only runs on epochs where `epoch % 10 == 9`.
3. `adapt_distributions` (t > 0, unless `--adaptation-strategy none`). It trains an adapter (`--adapter linear|mlp|attention`, where `AttentionAdapter` is the AdaGauss+ variant) to map old-model features to new-model features. Training lasts `nepochs // 2` epochs with fixed milestones 30/60/90 and `--lr-adapter`. It then pushes `--N` samples per old class through the adapter to re-estimate each mean and covariance.
4. `create_distributions` for the new classes, using features of each image and its horizontal flip.
5. Shrink and invert the covariances into `covs_inverted`. `eval()` classifies by Mahalanobis distance (`--classifier bayes`), with `nmc` and `linear` as alternatives. It always returns loss 0.
6. Diagnostics: singular values, covariance norms, Mahalanobis per task and adaptation KLD. These re-extract features over all seen training data after every task, which noticeably adds to runtime.

**Datasets.** The keys of `dataset_config.py` are the valid `--datasets` values.
- CIFAR-100 and MNIST download through torchvision and are held in memory.
- `tiny`, `imagenet_subset_kaggle`, `cub200`, `aircraft` and `domainnet` are folder datasets. Their `_ensure_*_prepared()` in `data_loader.py` regenerates `train.txt` / `test.txt` from the raw layout on every run.
- The scripts use `cifar100_icarl`, which fixes the iCaRL class order. Plain `cifar100` shuffles classes by seed.
- Train augmentations are also hard-coded per dataset in `get_transforms()`, matched by name substring ("cifar", "tiny", "imagenet_subset", ...). Editing the config dict alone doesn't change them.
- All scripts pass `--use-test-as-val`, so there is no held-out validation split and validation is the test set.

## Revision instrumentation (Reviewer #3)

`scripts/revision/` holds the second-round revision experiments. `run.sh` is the shared runner, taking `SETTING`, `METHOD`, `SEEDS`, `EXTRA` and `TAG`. It is wrapped by:
- `e1_paired.sh`: AdaGauss vs AdaGauss+, paired by seed.
- `e2_separation.sh`: full vs w/o SL.
- `e3_lambda.sh`, `e4_gamma_sep.sh`: λ and γ_sep sweeps.
- `e5_k_scaling.sh`: timing only.

The analysis scripts `paired_stats.py`, `separation_analysis.py` and `profile_summary.py` read run folders through `runs.py`. Every run in a folder is matched to its files by timestamp.

What every `ada_gauss` run now writes, beyond the FACIL outputs:
- `results/preds-t<t>-<stamp>.npz`: per-sample test predictions at each step.
- A `profile` group in `raw_log`: time and peak GPU memory per phase (`backbone`, `adapter`, `distributions`, diagnostics), plus `backbone/epoch_time_s`.
- `backbone/sep_active_{intra,inter}` and `sep_viol_inter_share`, whenever L_sep is computed.

Opt-in flags:
- `--save-class-stats`: writes `class_stats-t*.npz`.
- `--sep-monitor`: computes the separation statistics even when γ_sep=0, and logs the Eq. 6 error against the exact covariance.
- `--sep-exact-cov`: trains with the exact covariance update instead of Eq. 6.
- `--no-diagnostics`: skips the diagnostic prints.

The first two leave training bit-identical (checked against HEAD on CPU). `--no-diagnostics` does not, because the diagnostic DataLoaders consume the global RNG.

## Gotchas

- **wandb:** enable it with `--log disk wandb` and configure it through the env vars `WANDB_PROJECT`, `WANDB_ENTITY`, `WANDB_RUN_GROUP` and `WANDB_MODE`. The `WANDB=1` toggle in the scripts does nothing in most of them. In `scripts/imagenet/imagenet-10x10.sh` it adds `--use-wandb ...` flags that no parser defines, which hits the "Unused args" crash.
- **Default mismatch in `ada_gauss.py`:** the CLI defaults are `--sep-margin 35.0` and `--gamma-sep 0.5`, but the `__init__` default margin is 10.0. The scripts always pass both flags: margin 10.0, and `--gamma-sep 1` everywhere except `cub-10x20.sh` and `cub-5x40.sh`, which use 0.5. The ImageNet script header comments say `gamma_sep=0.5`, but the flag they pass is 1.
- Approach-specific flags are documented in each file's `extra_parser()` (or via `--help`). `src/*/README.md` cover the FACIL internals: the approach base class, the dataset and transform system, networks and loggers.
