"""Fine-tune an ImageNet ResNet-18 to predict PetFinder AdoptionSpeed from photos.

Regression head (target 0-4, Smooth-L1 loss); listing prediction = mean over its
photos. Uses the SAME 5 rescuer-grouped dev folds as notebook 03, so the
out-of-fold (OOF) predictions can be stacked into the gradient-boosting model
without leakage on the held-out fold. The holdout is never trained on; each fold
model also predicts the holdout photos (averaged later, used only once).

    python image_model/finetune_cnn.py --tag full_aug_cos --folds 0 1 2 3 4 --predict-holdout
    python image_model/finetune_cnn.py --tag pilot --folds 0 --epochs 1 --limit 2000

Outputs
  image_model/runs/<tag>/log.csv                  per-epoch train/inner-val metrics
  data/processed/petfinder_cnn/<tag>_fold<k>.parquet   OOF photo predictions
  data/processed/petfinder_cnn/<tag>_fold<k>_holdout.parquet
  data/processed/petfinder_cnn/<tag>_fold<k>.pt   best weights (by inner-val listing Spearman)
"""
import torch  # must be imported before scikit-learn / utils (OpenMP clash)
import torchvision.models as tm
import torchvision.transforms as T

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
import utils  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold  # noqa: E402

OUT = utils.PROCESSED_DIR / "petfinder_cnn"
RUNS = Path(__file__).resolve().parent / "runs"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def photo_table(max_photos: int):
    """One row per photo (first `max_photos` per listing) for dev and holdout."""
    df = utils.load_petfinder()
    dev, hold = utils.petfinder_holdout_split(df)
    img = pd.read_parquet(utils.PETFINDER_FEATURES_PATH, columns=["PetID", "photo_num"])
    img = img[img.photo_num <= max_photos]
    folds = np.full(len(dev), -1)
    for k, (_, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=utils.SEED + 1)
                               .split(dev, dev.AdoptionSpeed, dev.RescuerID)):
        folds[b] = k
    dev = dev.assign(fold=folds)
    keep = ["PetID", "RescuerID", "AdoptionSpeed"]
    pd_dev = img.merge(dev[keep + ["fold"]], on="PetID")
    pd_hold = img.merge(hold[keep], on="PetID").assign(fold=-1)
    for t in (pd_dev, pd_hold):
        t["path"] = [str(utils.PETFINDER_DIR / "train_images" / f"{p}-{n}.jpg") for p, n in zip(t.PetID, t.photo_num)]
    return pd_dev.reset_index(drop=True), pd_hold.reset_index(drop=True)


CACHE = 176  # photos cached once at 176x176 (short side resized, center crop)


def build_cache(paths):
    """uint8 memmap (N, 176, 176, 3) of all photos, built once (~4.5 GB)."""
    from concurrent.futures import ThreadPoolExecutor
    OUT.mkdir(parents=True, exist_ok=True)
    f, idx = OUT / "photos176.u8", OUT / "photos176_index.parquet"
    if idx.exists() and pd.read_parquet(idx).path.tolist() == list(paths):
        return np.memmap(f, np.uint8, "r", shape=(len(paths), CACHE, CACHE, 3))
    tf = T.Compose([T.Resize(CACHE), T.CenterCrop(CACHE)])
    mm = np.memmap(f, np.uint8, "w+", shape=(len(paths), CACHE, CACHE, 3))

    def load(i):
        im = Image.open(paths[i])
        im.draft("RGB", (CACHE * 2, CACHE * 2))
        mm[i] = np.asarray(tf(im.convert("RGB")))
    with ThreadPoolExecutor(10) as ex:
        list(ex.map(load, range(len(paths))))
    mm.flush()
    pd.DataFrame({"path": list(paths)}).to_parquet(idx, index=False)
    return np.memmap(f, np.uint8, "r", shape=(len(paths), CACHE, CACHE, 3))


class GPUBatches:
    """Iterates (x, y) batches from the memmap; augmentation happens on the GPU."""

    def __init__(self, mm, rows, y, bs, shuffle, device, aug, size):
        self.mm, self.rows, self.y, self.bs, self.shuffle = mm, np.asarray(rows), np.asarray(y, np.float32), bs, shuffle
        self.dev, self.aug, self.size = device, aug, size
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    def __len__(self):
        return len(self.rows) // self.bs if self.shuffle else -(-len(self.rows) // self.bs)

    def __iter__(self):
        order = np.random.permutation(len(self.rows)) if self.shuffle else np.arange(len(self.rows))
        for s in range(0, len(self) * self.bs, self.bs):
            o = order[s:s + self.bs]
            r = self.rows[o]
            srt = np.argsort(r)  # sequential memmap reads
            x = np.empty((len(r), CACHE, CACHE, 3), np.uint8)
            x[srt] = self.mm[r[srt]]
            x = torch.from_numpy(x).to(self.dev).permute(0, 3, 1, 2).float().div_(255)
            yield self.transform(x), torch.from_numpy(self.y[o]).to(self.dev)

    def transform(self, x):
        n = len(x)
        if self.aug:  # per-sample random-resized crop + flip, then brightness/contrast/saturation jitter
            sc = torch.empty(n, device=self.dev).uniform_(.6, 1.).sqrt()
            tx = (torch.rand(n, device=self.dev) * 2 - 1) * (1 - sc)
            ty = (torch.rand(n, device=self.dev) * 2 - 1) * (1 - sc)
            fl = torch.where(torch.rand(n, device=self.dev) < .5, -1., 1.)
            th = torch.zeros(n, 2, 3, device=self.dev)
            th[:, 0, 0], th[:, 1, 1], th[:, 0, 2], th[:, 1, 2] = sc * fl, sc, tx, ty
            g = torch.nn.functional.affine_grid(th, (n, 3, self.size, self.size), align_corners=False)
            x = torch.nn.functional.grid_sample(x, g, align_corners=False)
            j = lambda: torch.empty(n, 1, 1, 1, device=self.dev).uniform_(.8, 1.2)
            gray = x.mean(1, keepdim=True)
            x = (x * j()).clamp(0, 1)
            m = x.mean((1, 2, 3), keepdim=True)
            x = ((x - m) * j() + m).clamp(0, 1)
            x = (gray + (x - gray) * j()).clamp(0, 1)
        else:
            o = (CACHE - self.size) // 2
            x = x[:, :, o:o + self.size, o:o + self.size]
        return (x - self.mean) / self.std


def build_model(mode: str):
    m = tm.resnet18(weights=tm.ResNet18_Weights.DEFAULT)
    m.fc = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(512, 1))
    for n, p in m.named_parameters():
        if mode == "frozen":
            p.requires_grad = n.startswith("fc")
        elif mode == "partial":
            p.requires_grad = n.startswith(("fc", "layer4"))
    return m




@torch.inference_mode()
def predict(m, dl, dev):
    m.eval()
    return np.concatenate([m(x).squeeze(1).float().cpu().numpy() for x, _ in dl])


def listing_metrics(t, pred):
    """Listing-level RMSE and Spearman of mean photo prediction vs AdoptionSpeed."""
    g = t.assign(pred=pred).groupby("PetID").agg(y=("AdoptionSpeed", "first"), p=("pred", "mean"))
    return float(np.sqrt(((g.y - g.p) ** 2).mean())), float(g.y.corr(g.p, method="spearman"))


def run_fold(a, k, dev_t, hold_t, device, mm):
    tr_all = dev_t[dev_t.fold != k]
    va = dev_t[dev_t.fold == k]
    # inner early-stopping split: 10% of the training rescuers
    i_tr, i_va = next(GroupShuffleSplit(1, test_size=.1, random_state=utils.SEED + k)
                      .split(tr_all, groups=tr_all.RescuerID))
    tr, iv = tr_all.iloc[i_tr], tr_all.iloc[i_va]
    if a.limit:
        tr = tr.sample(min(a.limit, len(tr)), random_state=0)
        iv = iv.sample(min(a.limit // 4, len(iv)), random_state=0)
    mk = lambda t, shuffle, aug, bs: GPUBatches(mm, t.row, t.AdoptionSpeed, bs, shuffle, device, aug, a.size)
    dl_tr, dl_iv = mk(tr, True, a.aug, a.bs), mk(iv, False, False, 128)
    m = build_model(a.mode).to(device)
    head = [p for n, p in m.named_parameters() if p.requires_grad and n.startswith("fc")]
    body = [p for n, p in m.named_parameters() if p.requires_grad and not n.startswith("fc")]
    groups = [{"params": head, "lr": a.lr_head}] + ([{"params": body, "lr": a.lr}] if body else [])
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    steps = a.epochs * len(dl_tr)
    if a.sched == "cosine":
        warm = len(dl_tr) // 2
        lam = lambda s: (s + 1) / warm if s < warm else .5 * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm)))
    else:
        lam = lambda s: 1.0
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    loss_fn = torch.nn.SmoothL1Loss()
    run_dir = RUNS / a.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ck = OUT / f"{a.tag}_fold{k}.pt"
    best, bad, log = -np.inf, 0, []
    for ep in range(a.epochs):
        m.train()
        if a.mode != "full":  # keep frozen BatchNorm statistics fixed
            for n, mod in m.named_modules():
                if isinstance(mod, torch.nn.BatchNorm2d) and not (a.mode == "partial" and n.startswith("layer4")):
                    mod.eval()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl_tr:
            loss = loss_fn(m(x).squeeze(1), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()
            tot, n = tot + loss.item() * len(y), n + len(y)
        p_iv = predict(m, dl_iv, device)
        iv_loss = float(loss_fn(torch.tensor(p_iv), torch.tensor(iv.AdoptionSpeed.to_numpy(np.float32))))
        rmse, rho = listing_metrics(iv, p_iv)
        log.append({"fold": k, "epoch": ep + 1, "train_loss": tot / n, "inner_val_loss": iv_loss,
                    "inner_val_listing_rmse": rmse, "inner_val_listing_spearman": rho,
                    "lr_body": opt.param_groups[-1]["lr"], "seconds": time.time() - t0})
        print({k2: round(v, 4) if isinstance(v, float) else v for k2, v in log[-1].items()}, flush=True)
        pd.DataFrame(log).to_csv(run_dir / f"log_fold{k}.csv", index=False)
        # early stopping / checkpoint on inner-val listing-level Spearman (what the
        # stacked model uses: a ranking turned into classes by cut-points)
        if rho > best + 1e-4:
            best, bad = rho, 0
            torch.save(m.state_dict(), ck)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop", flush=True)
                break
    m.load_state_dict(torch.load(ck, map_location=device))
    if a.limit:
        return
    va.assign(pred=predict(m, mk(va, False, False, 128), device))[["PetID", "photo_num", "pred"]] \
        .to_parquet(OUT / f"{a.tag}_fold{k}.parquet", index=False)
    if a.predict_holdout:
        hold_t.assign(pred=predict(m, mk(hold_t, False, False, 128), device))[["PetID", "photo_num", "pred"]] \
            .to_parquet(OUT / f"{a.tag}_fold{k}_holdout.parquet", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0])
    ap.add_argument("--mode", choices=["frozen", "partial", "full"], default="full")
    ap.add_argument("--aug", type=int, default=1)
    ap.add_argument("--sched", choices=["cosine", "constant"], default="cosine")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--max-photos", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--predict-holdout", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(utils.SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dev_t, hold_t = photo_table(6)
    hold_t["row"] = np.arange(len(dev_t), len(dev_t) + len(hold_t))
    dev_t["row"] = np.arange(len(dev_t))
    t0 = time.time()
    mm = build_cache(dev_t.path.tolist() + hold_t.path.tolist())
    print(f"photo cache ready ({time.time() - t0:.0f}s)", flush=True)
    dev_t, hold_t = dev_t[dev_t.photo_num <= a.max_photos], hold_t[hold_t.photo_num <= a.max_photos]
    print(f"{a.tag}: dev photos {len(dev_t):,}, holdout photos {len(hold_t):,}, device {device}, args {vars(a)}", flush=True)
    for k in a.folds:
        run_fold(a, k, dev_t, hold_t, device, mm)
