"""
============================================================================
  RectLU (m = 10)  --  Tiny ImageNet (64x64, 200 classes)
============================================================================
  Runs the ORIGINAL RectLU activation (Chomsiri & Noiumkar) at m = 10 on
  Tiny ImageNet, as the legacy baseline against which RCLU is compared on a
  benchmark harder than CIFAR-100: 64x64 RGB images across 200 classes,
  100k train / 10k val images.

      rectlum10 (RectLU, m = 10)

  RectLU(x) = 0                  for x < L
            = x * (x - L)^2 * m  for L <= x < 0   (central, cubic)
            = x                  for x >= 0
  with L = -sqrt(1/m), R = 0. The central cubic has a continuous first
  derivative everywhere (0 at L, 1 at 0); only the second derivative is
  discontinuous. m = 10 was the best value on CIFAR-100 in the original work.

  Tiny ImageNet is NOT bundled with torchvision; this script downloads it
  (~240 MB) to --data-root on first run (https then http, with a clear
  manual-download message if the host is unreachable), reorganizes both
  splits into per-class folders, and reads them with ImageFolder. The
  validation split is used as the test set. A 4-stage compact CNN (for
  64x64 input) is used.

  Default protocol: 1 dataset * 1 activation * 5 seeds * 30 epochs = 5 runs.
  Results are written to: ./results_rectlum10_tinyimagenet/
  USAGE:
      pip install torch torchvision scipy numpy pandas matplotlib
      python RectLUm10_TinyImageNet.py
      # on a low-RAM Windows machine, reduce DataLoader workers:
      python RectLUm10_TinyImageNet.py --workers 0
============================================================================
"""

import argparse, os, time, json, math, zipfile, shutil, urllib.request
from datetime import datetime, timedelta
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T

# ---------------------------------------------------------------------------
# 1.  THE NEW ACTIVATION FUNCTION
# ---------------------------------------------------------------------------
class RCLU(nn.Module):
    """
    RCLU (Raised-Cosine Linear Unit):
        RCLU(x) = x * F(x),   where F is the raised-cosine CDF
        F(x) = (1/2pi) sin(2pi x / W) + x/W + 0.5    on [-W/2, +W/2)
        with F = 0 for x < -W/2 and F = 1 for x >= +W/2.

    Args:
        W (float): support width (default 4.0). The active region is the
                   symmetric interval [-W/2, +W/2].
        learnable (bool): if True, W becomes a trainable parameter.

    Closed-form derivative (for reference):
        RCLU'(x) = F(x) + x * p(x),
        p(x)     = (1/W) * (1 + cos(2pi x / W))
    where the density p vanishes (together with its first derivative) at
    both endpoints, giving RCLU a continuous first derivative on R.
    """
    def __init__(self, W: float = 4.0, learnable: bool = False):
        super().__init__()
        import math as _m
        self._pi = _m.pi
        if learnable:
            self.W = nn.Parameter(torch.tensor(float(W)))
        else:
            self.register_buffer("W", torch.tensor(float(W)))

    def forward(self, x):
        W = self.W; pi = self._pi
        # CDF on the central branch, then clamp to [0,1] to realise the
        # zero-left / identity-right regimes outside [-W/2, +W/2).
        # The central formula automatically equals 0 at x = -W/2 and
        # equals 1 at x = +W/2, but clamping is kept for numerical safety.
        Fc = (1.0/(2*pi)) * torch.sin(2*pi*x / W) + x / W + 0.5
        F  = torch.clamp(Fc, 0.0, 1.0)
        return x * F



class RectLU(nn.Module):
    """
    RectLU (Rectangle Linear Unit) -- the ORIGINAL activation of Chomsiri &
    Noiumkar as published at DAMT-NCON (the v1 formulation), used here as the
    legacy baseline. Re-implemented under THIS paper's architecture and
    protocol so it is compared with RCLU and the smooth baselines on an
    apples-to-apples basis.

        RectLU(x) = 0                    for x < L
                  = x * (x - L)^2 * m    for L <= x < 0   (central, cubic)
                  = x                    for x >= 0
    with L = -sqrt(1/m) and R = 0.

    The central branch is a cubic with a double root at L, so the FIRST
    derivative is continuous at both endpoints (0 at x = L and 1 at x = 0);
    only the SECOND derivative is discontinuous. The parameter m sets the
    width/depth of the negative dip (larger m -> narrower, shallower; m = 10
    gives L ~ -0.316). m = 10 was the best-performing value on CIFAR-100 in
    the original work (the published code default was m = 1.2).

    NOTE: this reproduces the original TensorFlow implementation exactly
    (mid = x * (x - L) * (x - L) * m); it is the cubic v1 form.
    """
    def __init__(self, m: float = 10.0):
        super().__init__()
        import math as _m
        self.m = float(m)
        self.L = -_m.sqrt(1.0 / self.m)   # L = -sqrt(1/m) ; R = 0

    def forward(self, x):
        L, m = self.L, self.m
        central = x * (x - L) * (x - L) * m    # x * (x - L)^2 * m  (cubic, v1)
        return torch.where(x < L, torch.zeros_like(x),
                           torch.where(x < 0, central, x))


# ---------------------------------------------------------------------------
# 2.  ACTIVATION REGISTRY  (baselines + ours)
# ---------------------------------------------------------------------------
def make_activation(name: str):
    """Activation registry. RCLU is the W-only version; baselines are PyTorch built-ins."""
    name = name.lower()
    if name == "rectlum10":
        return RectLU(m=10.0)                       # original RectLU, default m = 10
    if name == "rcluw4":
        return RCLU(W=4.0, learnable=False)         # W = 4 (default width)
    if name == "rclu":
        return RCLU(W=4.0, learnable=False)         # default
    if name == "rcluw2pi":
        return RCLU(W=6.283185307179586, learnable=False)  # W = 2*pi (natural width)
    if name == "rcluw8":
        return RCLU(W=8.0,  learnable=False)
    if name == "rcluw10":
        return RCLU(W=10.0, learnable=False)
    if name == "rcluw12":
        return RCLU(W=12.0, learnable=False)
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name in ("swish", "silu"):
        return nn.SiLU()
    if name == "elu":
        return nn.ELU()
    raise ValueError(f"unknown activation: {name}")

ACTIVATIONS = ['rectlum10']


# ---------------------------------------------------------------------------
# 3.  MODELS
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    """Small MLP for MNIST (matches the shallow setup in the RectLU papers)."""
    def __init__(self, act_name, in_dim=784, hidden=128, n_classes=10):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act1 = make_activation(act_name)
        self.fc2 = nn.Linear(hidden, hidden)
        self.act2 = make_activation(act_name)
        self.out = nn.Linear(hidden, n_classes)

    def forward(self, x):
        x = self.flatten(x)
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        return self.out(x)


class SmallCNN(nn.Module):
    """Compact CNN for CIFAR-10 / CIFAR-100."""
    def __init__(self, act_name, n_classes=10):
        super().__init__()
        def act():
            return make_activation(act_name)
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),  nn.BatchNorm2d(32), act(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), act(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), act(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), act(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), act(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), act(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), act(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class TinyImageNetCNN(nn.Module):
    """Compact 4-stage CNN for 64x64 Tiny ImageNet (200 classes).

    Same design philosophy as SmallCNN but with one extra downsampling stage
    so that a 64x64 input is reduced 64 -> 32 -> 16 -> 8 -> 4 before the
    classifier (SmallCNN does 32 -> 16 -> 8 -> 4 for CIFAR's 32x32 input)."""
    def __init__(self, act_name, n_classes=200):
        super().__init__()
        def act():
            return make_activation(act_name)
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),   nn.BatchNorm2d(32),  act(),
            nn.Conv2d(32, 32, 3, padding=1),  nn.BatchNorm2d(32),  act(),
            nn.MaxPool2d(2),                                              # 64 -> 32
            nn.Conv2d(32, 64, 3, padding=1),  nn.BatchNorm2d(64),  act(),
            nn.Conv2d(64, 64, 3, padding=1),  nn.BatchNorm2d(64),  act(),
            nn.MaxPool2d(2),                                              # 32 -> 16
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), act(),
            nn.Conv2d(128, 128, 3, padding=1),nn.BatchNorm2d(128), act(),
            nn.MaxPool2d(2),                                              # 16 -> 8
            nn.Conv2d(128, 256, 3, padding=1),nn.BatchNorm2d(256), act(),
            nn.Conv2d(256, 256, 3, padding=1),nn.BatchNorm2d(256), act(),
            nn.MaxPool2d(2),                                              # 8 -> 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512), act(),
            nn.Dropout(0.3),
            nn.Linear(512, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# 4.  DATA
# ---------------------------------------------------------------------------
TINYIMAGENET_URLS = [
    "https://cs231n.stanford.edu/tiny-imagenet-200.zip",
    "http://cs231n.stanford.edu/tiny-imagenet-200.zip",
]


def _download_tinyimagenet(zip_path):
    """Try each mirror in turn (https first). Uses a browser User-Agent and a
    timeout. Returns True on success, False if every URL failed."""
    for url in TINYIMAGENET_URLS:
        try:
            print(f"Downloading Tiny ImageNet (~240 MB) from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(zip_path, "wb") as f:
                shutil.copyfileobj(r, f)
            return True
        except Exception as e:
            print(f"  failed: {e}")
            if os.path.exists(zip_path):
                try:
                    os.remove(zip_path)
                except OSError:
                    pass
    return False


def prepare_tinyimagenet(data_root):
    """Download (first run) and prepare Tiny ImageNet. Reorganizes the
    validation split into per-class folders so both splits can be read with
    torchvision ImageFolder. Returns (train_dir, val_dir). Idempotent."""
    root = os.path.join(data_root, "tiny-imagenet-200")
    train_dir = os.path.join(root, "train")
    val_dir = os.path.join(root, "val")
    if not os.path.isdir(train_dir):
        os.makedirs(data_root, exist_ok=True)
        zip_path = os.path.join(data_root, "tiny-imagenet-200.zip")
        if not os.path.exists(zip_path):
            if not _download_tinyimagenet(zip_path):
                raise RuntimeError(
                    "\n" + "=" * 70 + "\n"
                    "Could not download Tiny ImageNet automatically (network/DNS issue;\n"
                    "the cs231n.stanford.edu host is often unreachable).\n\n"
                    "MANUAL FIX -- download the file once in a web browser from:\n"
                    "    https://cs231n.stanford.edu/tiny-imagenet-200.zip\n"
                    "    (or any mirror, e.g. the Kaggle 'tiny-imagenet' dataset, or a\n"
                    "     Hugging Face mirror)\n\n"
                    "then put the downloaded file at exactly this path:\n"
                    "    " + os.path.abspath(zip_path) + "\n\n"
                    "OR unzip it yourself so that this folder exists:\n"
                    "    " + os.path.abspath(root) + "\n\n"
                    "and run the script again -- it will detect the file and continue.\n"
                    + "=" * 70)
        print("Extracting Tiny ImageNet ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(data_root)
    # Flatten train/<wnid>/images/*.JPEG into train/<wnid>/*.JPEG (only once)
    # so ImageFolder works regardless of torchvision version.
    if os.path.isdir(train_dir):
        for wnid in os.listdir(train_dir):
            cls = os.path.join(train_dir, wnid)
            img = os.path.join(cls, "images")
            if os.path.isdir(img):
                for fn in os.listdir(img):
                    shutil.move(os.path.join(img, fn), os.path.join(cls, fn))
                try:
                    os.rmdir(img)
                except OSError:
                    pass
    # Reorganize val/images/*.JPEG into val/<wnid>/*.JPEG (only once).
    val_images = os.path.join(val_dir, "images")
    val_ann = os.path.join(val_dir, "val_annotations.txt")
    if os.path.isdir(val_images) and os.path.exists(val_ann):
        print("Reorganizing Tiny ImageNet validation set into class folders ...")
        with open(val_ann) as f:
            for line in f:
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                fname, wnid = parts[0], parts[1]
                cls_dir = os.path.join(val_dir, wnid)
                os.makedirs(cls_dir, exist_ok=True)
                s = os.path.join(val_images, fname)
                if os.path.exists(s):
                    shutil.move(s, os.path.join(cls_dir, fname))
        try:
            os.rmdir(val_images)
        except OSError:
            pass
    return train_dir, val_dir


def get_loaders(dataset, batch_size=128, data_root="./data", num_workers=0):
    if dataset == "mnist":
        tf = T.Compose([T.ToTensor(), T.Normalize((0.1307,), (0.3081,))])
        train = torchvision.datasets.MNIST(data_root, train=True,  download=True, transform=tf)
        test  = torchvision.datasets.MNIST(data_root, train=False, download=True, transform=tf)
        n_classes, model_kind = 10, "mlp"
    elif dataset == "cifar10":
        tf_train = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                              T.ToTensor(), T.Normalize((0.4914,0.4822,0.4465),(0.2470,0.2435,0.2616))])
        tf_test  = T.Compose([T.ToTensor(), T.Normalize((0.4914,0.4822,0.4465),(0.2470,0.2435,0.2616))])
        train = torchvision.datasets.CIFAR10(data_root, train=True,  download=True, transform=tf_train)
        test  = torchvision.datasets.CIFAR10(data_root, train=False, download=True, transform=tf_test)
        n_classes, model_kind = 10, "cnn"
    elif dataset == "cifar100":
        tf_train = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                              T.ToTensor(), T.Normalize((0.5071,0.4865,0.4409),(0.2673,0.2564,0.2762))])
        tf_test  = T.Compose([T.ToTensor(), T.Normalize((0.5071,0.4865,0.4409),(0.2673,0.2564,0.2762))])
        train = torchvision.datasets.CIFAR100(data_root, train=True,  download=True, transform=tf_train)
        test  = torchvision.datasets.CIFAR100(data_root, train=False, download=True, transform=tf_test)
        n_classes, model_kind = 100, "cnn"
    elif dataset == "tinyimagenet":
        # Tiny ImageNet: 64x64 RGB, 200 classes, 100k train / 10k val images.
        train_dir, val_dir = prepare_tinyimagenet(data_root)
        mean, std = (0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821)
        tf_train = T.Compose([T.RandomCrop(64, padding=8), T.RandomHorizontalFlip(),
                              T.ToTensor(), T.Normalize(mean, std)])
        tf_test  = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        train = torchvision.datasets.ImageFolder(train_dir, transform=tf_train)
        test  = torchvision.datasets.ImageFolder(val_dir,   transform=tf_test)
        n_classes, model_kind = 200, "cnn64"
    else:
        raise ValueError(dataset)

    # DataLoader settings tuned for systems with limited RAM (~8 GB) and a
    # 2-core CPU (e.g. Intel i3). On Windows + GPU these settings are usually
    # the safest and often the fastest combination:
    #   num_workers=0     -> no extra processes (saves RAM, avoids Windows
    #                        worker spawn overhead). Set to 2 if your CPU is
    #                        much stronger and RAM is comfortable.
    #   pin_memory=False  -> disable pinned (locked) RAM, which can starve a
    #                        small-RAM system. The speed cost is small.
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    test_loader  = DataLoader(test,  batch_size=128, shuffle=False,
                              num_workers=num_workers, pin_memory=pin)
    return train_loader, test_loader, n_classes, model_kind


def build_model(model_kind, act_name, n_classes):
    if model_kind == "mlp":
        return MLP(act_name, n_classes=n_classes)
    if model_kind == "cnn64":
        return TinyImageNetCNN(act_name, n_classes=n_classes)
    return SmallCNN(act_name, n_classes=n_classes)


# ---------------------------------------------------------------------------
# 5.  TRAIN / EVAL
# ---------------------------------------------------------------------------
def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item(); total += y.numel()
    return correct / total

def train_one(dataset, act_name, seed, epochs, lr, device, epoch_ckpt_dir=None,
              batch_size=128, num_workers=0, data_root="./data"):
    set_seed(seed)
    train_loader, test_loader, n_classes, model_kind = get_loaders(
        dataset, batch_size=batch_size, data_root=data_root, num_workers=num_workers)
    model = build_model(model_kind, act_name, n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    # ---- epoch-level checkpoint (lets a single run resume mid-training) ----
    start_ep = 0
    best_acc = 0.0
    ep_ckpt = None
    if epoch_ckpt_dir is not None:
        os.makedirs(epoch_ckpt_dir, exist_ok=True)
        ep_ckpt = os.path.join(epoch_ckpt_dir, f"epoch_{dataset}_{act_name}_seed{seed}.pt")
        if os.path.exists(ep_ckpt):
            try:
                state = torch.load(ep_ckpt, map_location=device, weights_only=True)
                model.load_state_dict(state["model"])
                opt.load_state_dict(state["opt"])
                sched.load_state_dict(state["sched"])
                start_ep = state["epoch"] + 1
                best_acc = state["best_acc"]
                print(f"      (resumed {act_name}/seed{seed} from epoch {start_ep}/{epochs})")
            except Exception as e:
                print(f"      (could not load epoch checkpoint, starting run over: {e})")
                start_ep, best_acc = 0, 0.0

    for ep in range(start_ep, epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
        sched.step()
        acc = evaluate(model, test_loader, device)
        best_acc = max(best_acc, acc)
        # save epoch checkpoint (crash-safe: write to temp then rename)
        if ep_ckpt is not None:
            tmp = ep_ckpt + ".tmp"
            torch.save({"model":model.state_dict(), "opt":opt.state_dict(),
                        "sched":sched.state_dict(), "epoch":ep, "best_acc":best_acc}, tmp)
            os.replace(tmp, ep_ckpt)   # atomic on same filesystem
    final_acc = evaluate(model, test_loader, device)
    # run finished: remove the per-epoch checkpoint to save space
    if ep_ckpt is not None and os.path.exists(ep_ckpt):
        os.remove(ep_ckpt)
    return {"final_acc": final_acc, "best_acc": best_acc}


# ---------------------------------------------------------------------------
# 6.  STATISTICS
# ---------------------------------------------------------------------------
def pairwise_ttests(results_by_act, alpha=0.05):
    """results_by_act: {act: [acc_seed1, acc_seed2, ...]}  -> list of comparison dicts"""
    try:
        from scipy import stats
    except ImportError:
        print("scipy not installed; skipping t-tests"); return []
    acts = list(results_by_act.keys())
    out = []
    for i in range(len(acts)):
        for j in range(i+1, len(acts)):
            a, b = acts[i], acts[j]
            va, vb = np.array(results_by_act[a]), np.array(results_by_act[b])
            tstat, p = stats.ttest_ind(va, vb, equal_var=False)
            if p < alpha:
                winner = a if va.mean() > vb.mean() else b
                verdict = f"{a} > {b}" if winner == a else f"{b} > {a}"
            else:
                verdict = "no_consistent_difference"
            out.append({"pair": f"{a} vs {b}",
                        "mean_a": round(va.mean(),4), "mean_b": round(vb.mean(),4),
                        "p_value": float(f"{p:.4g}"), "verdict": verdict})
    return out


# ---------------------------------------------------------------------------
# 7.  CHECKPOINTING  (resume after a crash / power loss)
# ---------------------------------------------------------------------------
# Strategy: every finished (dataset, activation, seed) run is appended
# immediately to a JSON-lines checkpoint file. On startup we read that file
# and skip any run already completed, so an interrupted job resumes from the
# nearest point instead of restarting from zero.

def _job_key(dataset, act, seed):
    return f"{dataset}|{act}|{seed}"

def load_checkpoint(ckpt_path):
    """Return (done_dict, rows_list). done_dict maps job_key -> result row."""
    done = {}
    rows = []
    if os.path.exists(ckpt_path):
        with open(ckpt_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    # a half-written final line (e.g. power loss mid-write) is ignored
                    continue
                done[_job_key(rec["dataset"], rec["activation"], rec["seed"])] = rec
                rows.append(rec)
    return done, rows

def append_checkpoint(ckpt_path, rec):
    """Append one completed run and flush to disk immediately (crash-safe)."""
    with open(ckpt_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())   # force write to disk so a power loss right after won't lose it


def _fmt_hms(seconds):
    seconds = int(round(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h}h {m}m {s}s"
    if m > 0:
        return f"{m}m {s}s"
    return f"{s}s"


# ---------------------------------------------------------------------------
# 8.  MAIN
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=['tinyimagenet'])
    ap.add_argument("--activations", nargs="+", default=ACTIVATIONS)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4,
                    help="DataLoader workers (Tiny ImageNet benefits from >=2; set 0 on low-RAM Windows)")
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--outdir", default="./results_rectlum10_tinyimagenet")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore any existing checkpoint and start over")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.outdir, exist_ok=True)
    ckpt_path = os.path.join(args.outdir, "checkpoint.jsonl")
    if args.fresh and os.path.exists(ckpt_path):
        os.remove(ckpt_path)
        print("(--fresh) removed existing checkpoint; starting from scratch")

    print(f"device = {device}")

    # ---- build the full list of jobs in execution order ----
    jobs = []
    for dataset in args.datasets:
        for act in args.activations:
            for seed in range(args.seeds):
                jobs.append((dataset, act, seed))
    total_jobs = len(jobs)

    # ---- load any previous progress ----
    done, all_rows = load_checkpoint(ckpt_path)
    done = {k: v for k, v in done.items()}
    # keep only rows that belong to the current run configuration
    n_already = sum(1 for (d, a, s) in jobs if _job_key(d, a, s) in done)
    if n_already > 0:
        print(f"Resuming: {n_already}/{total_jobs} runs already completed "
              f"(found in {ckpt_path}). Skipping those and continuing.")
    else:
        print(f"Starting fresh: {total_jobs} runs to perform.")

    # ---- timing bookkeeping for ETA ----
    durations = [rec["seconds"] for rec in all_rows if "seconds" in rec]  # reuse past timings for ETA

    completed = n_already
    for idx, (dataset, act, seed) in enumerate(jobs):
        key = _job_key(dataset, act, seed)
        if key in done:
            continue  # already finished in a previous (possibly interrupted) run

        t0 = time.time()
        r = train_one(dataset, act, seed, args.epochs, args.lr, device,
                      epoch_ckpt_dir=os.path.join(args.outdir, "epoch_ckpt"),
                      batch_size=args.batch_size, num_workers=args.workers,
                      data_root=args.data_root)
        dt = time.time() - t0
        durations.append(dt)

        rec = {"dataset": dataset, "activation": act, "seed": seed,
               "final_acc": r["final_acc"], "best_acc": r["best_acc"],
               "seconds": round(dt, 1)}
        append_checkpoint(ckpt_path, rec)   # <-- saved to disk immediately
        all_rows.append(rec)
        done[key] = rec
        completed += 1

        # ---- progress + current time + ETA ----
        now = datetime.now()
        avg = sum(durations) / len(durations)
        remaining_jobs = total_jobs - completed
        eta_seconds = remaining_jobs * avg
        finish_time = now + timedelta(seconds=eta_seconds)

        # what runs are still pending (next few)
        pending = [(d, a, s) for (d, a, s) in jobs
                   if _job_key(d, a, s) not in done]
        next_preview = ", ".join(f"{d}/{a}/seed{s}" for (d, a, s) in pending[:3])
        if len(pending) > 3:
            next_preview += f", ... (+{len(pending) - 3} more)"
        if not pending:
            next_preview = "none — this was the last run"

        print(f"[{now:%Y-%m-%d %H:%M:%S}] "
              f"DONE {dataset}/{act}/seed{seed}: "
              f"final={r['final_acc']:.4f} best={r['best_acc']:.4f} (took {_fmt_hms(dt)})")
        print(f"    progress : {completed}/{total_jobs} runs "
              f"({100.0*completed/total_jobs:.1f}%)")
        print(f"    next up  : {next_preview}")
        print(f"    time left: ~{_fmt_hms(eta_seconds)}  "
              f"(est. finish {finish_time:%Y-%m-%d %H:%M:%S})")

    # ---- aggregate results from all_rows (works whether resumed or fresh) ----
    summary = {}
    for dataset in args.datasets:
        summary[dataset] = {}
        results_by_act = {}
        for act in args.activations:
            accs = [rec["final_acc"] for rec in all_rows
                    if rec["dataset"] == dataset and rec["activation"] == act]
            if not accs:
                continue
            results_by_act[act] = accs
            m, s = float(np.mean(accs)), float(np.std(accs))
            summary[dataset][act] = {"mean": round(m, 4), "std": round(s, 4)}
            print(f"  => {dataset}/{act}: {m:.4f} ± {s:.4f}  (n={len(accs)})")
        summary[dataset]["_ttests"] = pairwise_ttests(results_by_act)

    # ---- write CSV / JSON outputs ----
    try:
        import pandas as pd
        df = pd.DataFrame(all_rows)
        df.to_csv(os.path.join(args.outdir, "raw_results.csv"), index=False)
        for dataset in args.datasets:
            sub = df[df.dataset == dataset]
            if len(sub) == 0:
                continue
            sub = (sub.groupby("activation")["final_acc"]
                   .agg(["mean", "std"]).sort_values("mean", ascending=False))
            sub.to_csv(os.path.join(args.outdir, f"summary_{dataset}.csv"))
            print(f"\n=== {dataset} ranking ===\n{sub}")
    except ImportError:
        print("pandas not installed; raw rows saved as JSON instead")
        with open(os.path.join(args.outdir, "raw_results.json"), "w") as f:
            json.dump(all_rows, f, indent=2)

    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAll done at {datetime.now():%Y-%m-%d %H:%M:%S}. Results in: {args.outdir}/")
    print("Files: checkpoint.jsonl (resume log), raw_results.csv, summary_<dataset>.csv, summary.json")
    print("Tip: re-running the same command resumes from the checkpoint; add --fresh to start over.")


if __name__ == "__main__":
    main()
