# RCLU — Raised-Cosine Linear Unit

Reference implementation and experiment scripts for the paper
**“RCLU: A Smooth Compact-Support Raised-Cosine Linear Unit with a Tunable Width Parameter for Image Classification.”**

RCLU is an activation function built by the same three-step recipe as GELU
(define a probability density → integrate to a CDF → multiply by the input `x`),
but with a **raised-cosine density on a finite interval**. The result is an
activation that is **twice continuously differentiable (C²)** *and* has
**compact support**: it is exactly `0` to the left of its support and exactly
the identity to its right, with a single width parameter `W` controlling the
size of the smooth transition region.

This repository contains the exact scripts used to produce the tables and
figures in the paper. Every script shares one fixed training protocol, so all
activations are compared on an apples-to-apples basis.

---

## 1. Requirements

* **Python ≥ 3.9**
* PyTorch and torchvision (GPU strongly recommended for SVHN/CIFAR/Tiny ImageNet)
* NumPy, SciPy, pandas, matplotlib

Install everything with:

```bash
pip install -r requirements.txt
```

For GPU support, install the PyTorch build matching your CUDA version from
<https://pytorch.org/get-started/locally/> instead of the plain `pip` wheels.

The standard datasets (MNIST, Fashion-MNIST, SVHN, CIFAR-10, CIFAR-100) are
downloaded automatically by torchvision on first run. Tiny ImageNet is handled
separately — see [Section 7](#7-tiny-imagenet-data).

---

## 2. The activations

**RCLU (Raised-Cosine Linear Unit)** — `RCLU(x) = x · F(x)`, where `F` is the
raised-cosine CDF on the symmetric interval `[−W/2, +W/2]`:

```
F(x) = (1 / 2π)·sin(2π x / W) + x/W + 1/2      for −W/2 ≤ x < W/2
F(x) = 0                                        for x < −W/2
F(x) = 1                                        for x ≥ +W/2
```

`W` is the only hyperparameter (the support width). The default is `W = 4`.

**RectLU v1 (Rectangle Linear Unit, legacy baseline)** — the original
single-parameter activation of Chomsiri & Noiumkar (DAMT-NCON), re-implemented
here under this paper’s architecture and protocol for a fair comparison:

```
RectLU(x) = 0                  for x < L
          = x · (x − L)² · m   for L ≤ x < 0      (cubic central branch)
          = x                  for x ≥ 0
with  L = −√(1/m),  R = 0.      default m = 10
```

**Baselines** — ReLU, ELU, GELU, and Swish (SiLU) are the standard PyTorch
implementations.

### Activation registry keys

The scripts select activations by string name. The keys understood by the
registry are:

| Key | Activation |
|-----|------------|
| `rclu` | RCLU with `W = 4` (default) |
| `rcluw2pi` | RCLU with `W = 2π ≈ 6.283` (natural bump width) |
| `rcluw8` | RCLU with `W = 8` |
| `rcluw10` | RCLU with `W = 10` |
| `rcluw12` | RCLU with `W = 12` |
| `relu` | ReLU |
| `elu` | ELU |
| `gelu` | GELU |
| `swish` (or `silu`) | Swish / SiLU |
| `rectlum10` | RectLU v1 with `m = 10` |

Dataset keys are: `mnist`, `fashionmnist`, `svhn`, `cifar10`, `cifar100`,
`tinyimagenet`.

---

## 3. Quick start

Run the main comparison on the three core datasets with default settings
(RCLU `W = 4` vs ReLU/ELU/GELU/Swish, 5 seeds, 30 epochs):

```bash
python rclu_main_MNIST_CIFAR10_CIFAR100.py
```

Run a single dataset only, or do a fast smoke test first:

```bash
# CIFAR-100 only
python rclu_main_MNIST_CIFAR10_CIFAR100.py --datasets cifar100

# quick check: 2 seeds, 15 epochs
python rclu_main_MNIST_CIFAR10_CIFAR100.py --datasets cifar100 --seeds 2 --epochs 15
```

---

## 4. Scripts

The ten scripts fall into four groups. All of them write their results to a
per-script output directory (see [Section 6](#6-outputs)) and can be resumed if
interrupted.

### A. Main comparison — RCLU (W = 4) vs the four baselines

These two scripts together cover the five-dataset main comparison (Table I /
Table II of the paper). Activations: `rclu, relu, elu, gelu, swish`.

| Script | Datasets | Default output dir |
|--------|----------|--------------------|
| `rclu_main_MNIST_CIFAR10_CIFAR100.py` | MNIST, CIFAR-10, CIFAR-100 | `./results_main_mnist_cifar` |
| `rclu_main_FASHIONMNIST_SVHN.py` | Fashion-MNIST, SVHN | `./results_main_fashion_svhn` |

```bash
python rclu_main_MNIST_CIFAR10_CIFAR100.py
python rclu_main_FASHIONMNIST_SVHN.py
```

### B. Width ablation — the role of W

These supply the extra width values for the W-ablation study (Section IV-E,
Fig. 7, Table III). Combined with `rclu` (W = 4) from group A, they give the
full sweep `W ∈ {4, 2π, 8, 10, 12}`.

| Script | Activations | Datasets | Default output dir |
|--------|-------------|----------|--------------------|
| `rclu_w8_w12_MNIST_CIFAR10_CIFAR100.py` | `rcluw8, rcluw12` | MNIST, CIFAR-10, CIFAR-100 | `./results_w8w12_mnist_cifar` |
| `rclu_w8_w12_FASHIONMNIST_SVHN.py` | `rcluw8, rcluw12` | Fashion-MNIST, SVHN | `./results_w8w12_fashion_svhn` |
| `rclu_w2pi_w10_MNIST_CIFAR10_CIFAR100.py` | `rcluw2pi, rcluw10` | MNIST, CIFAR-10, CIFAR-100 | `./results_w2pi_w10_mnist_cifar` |
| `rclu_w2pi_w10_FASHIONMNIST_SVHN.py` | `rcluw2pi, rcluw10` | Fashion-MNIST, SVHN | `./results_w2pi_w10_fashion_svhn` |

```bash
python rclu_w8_w12_MNIST_CIFAR10_CIFAR100.py
python rclu_w2pi_w10_MNIST_CIFAR10_CIFAR100.py
```

### C. Tiny ImageNet — a benchmark harder than CIFAR-100

64×64 RGB images, 200 classes (Section IV-F, Fig. 10). These scripts add the
options `--batch-size`, `--workers`, and `--data-root`, and use a deeper
four-stage CNN suited to 64×64 inputs.

| Script | Activations | Default output dir |
|--------|-------------|--------------------|
| `RCLUw8_Swish_GELU_TinyImageNet.py` | `rcluw8, swish, gelu` | `./results_tinyimagenet` |
| `RCLUw4_RCLUw12_TinyImageNet.py` | `rcluw4, rcluw12` | `./results_rclu_w4_w12_tinyimagenet` |

```bash
python RCLUw8_Swish_GELU_TinyImageNet.py
python RCLUw4_RCLUw12_TinyImageNet.py
```

### D. RectLU legacy baseline (Section IV-F)

The original RectLU v1 (`m = 10`) re-run under this paper’s protocol, used only
for the RCLU-vs-RectLU comparison on the two hardest benchmarks.

| Script | Datasets | Default output dir |
|--------|----------|--------------------|
| `RectLUm10_MNIST_CIFAR10_CIFAR100.py` | CIFAR-100 (default) | `./results_rectlum10_mnist_cifar` |
| `RectLUm10_TinyImageNet.py` | Tiny ImageNet | `./results_rectlum10_tinyimagenet` |

```bash
# RectLU on CIFAR-100 (default for this script)
python RectLUm10_MNIST_CIFAR10_CIFAR100.py

# add the easier datasets too, if desired
python RectLUm10_MNIST_CIFAR10_CIFAR100.py --datasets cifar100 cifar10 mnist

# RectLU on Tiny ImageNet
python RectLUm10_TinyImageNet.py
```

---

## 5. Command-line options

All scripts accept the following options:

| Option | Default | Meaning |
|--------|---------|---------|
| `--datasets` | per script | One or more dataset keys to run |
| `--activations` | per script | Override the activations to compare |
| `--seeds` | `5` | Number of independent random seeds |
| `--epochs` | `30` | Training epochs per run |
| `--lr` | `1e-3` | Adam learning rate |
| `--outdir` | per script | Where results are written |
| `--fresh` | off | Ignore any saved checkpoint and start over |

The Tiny ImageNet scripts add:

| Option | Default | Meaning |
|--------|---------|---------|
| `--batch-size` | `128` | Mini-batch size |
| `--workers` | `4` | DataLoader worker processes |
| `--data-root` | `./data` | Where Tiny ImageNet is downloaded/extracted |

> **Tip — comparing a new activation cleanly:** point `--outdir` at a fresh
> directory (or pass `--fresh`) so the run does not resume an older result that
> used a different setting.

---

## 6. Outputs

Each run directory contains:

* **`checkpoint.jsonl`** — one line per finished `(dataset, activation, seed)`
  run; used to resume an interrupted job automatically.
* **`raw_results.json`** (or `raw_results.csv`) — every run with its
  final-epoch test accuracy, best accuracy, and elapsed seconds.
* **`summary.json`** — mean ± standard deviation of the test accuracy per
  `(dataset, activation)`.

These files are the direct source of the numbers reported in the paper.

---

## 7. Tiny ImageNet data

Tiny ImageNet is **not** part of torchvision. The Tiny ImageNet scripts try to
download `tiny-imagenet-200.zip` (~240 MB) automatically into `--data-root`
(default `./data`) and arrange it as an `ImageFolder`.

If the automatic download fails (the Stanford host is sometimes unreachable),
download the archive manually and place it at:

```
<data-root>/tiny-imagenet-200.zip
```

then re-run the script — it will detect the file, extract it, and continue. The
official test split has no public labels, so the **validation split is used as
the test set**.

---

## 8. Reproducing the paper

| Paper element | Script(s) |
|---------------|-----------|
| Table I / II — five-dataset main comparison | `rclu_main_*` (group A) |
| Table III, Fig. 7 — width ablation W ∈ {4, 2π, 8, 10, 12} | group A (`rclu`) + group B |
| Fig. 8 — gap to Swish vs. difficulty | groups A and B |
| Table IV, Fig. 10 — RCLU vs RectLU on the hard benchmarks | groups C and D |

---

## 9. Experimental protocol (identical across all scripts)

* **Optimizer:** Adam, learning rate `1e-3`
* **Schedule:** cosine annealing (`CosineAnnealingLR`, `T_max = epochs`)
* **Epochs:** 30 · **Seeds:** 5 · **Batch size:** 128
* **Models:** a shallow MLP for MNIST / Fashion-MNIST; a compact CNN for SVHN /
  CIFAR-10 / CIFAR-100; a four-stage CNN for Tiny ImageNet (64×64)
* **Augmentation:** random crop (pad 4) + horizontal flip for the natural-image
  datasets
* **Reported metric:** mean ± std of final-epoch **test** accuracy over the
  seeds (validation split for Tiny ImageNet)

The only thing that changes between conditions is the activation function;
every other architectural and training choice is held fixed.

---

## 10. Citation

```bibtex
@article{chomsiri_rclu,
  title   = {RCLU: A Smooth Compact-Support Raised-Cosine Linear Unit
             with a Tunable Width Parameter for Image Classification},
  author  = {Chomsiri, Thawatchai},
  year    = {2025}
}
```

## License

Released under the MIT License — see the [`LICENSE`](LICENSE) file for details.
