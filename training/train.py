"""Step 6b: supervised training noisy -> clean on the synthetic set (R6 architecture).

Loss: L2 in transmission units,  mean( ((out - clean) / max(ob, OB_FLOOR))^2 ),
so dark regions weigh as much as bright ones; outside the beam field (ob ~ 0) the
weight is capped by OB_FLOOR.
Random crops + 8-fold rot/flip. Validation on the fixed synthetic val set (full 256²).

Run from the repo root:  python training/train.py [--steps 20000] [--crop 128] [--batch 16]
"""
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch

from model import Dilated2d

HERE = Path(__file__).resolve().parent
DATA = HERE / "output" / "data"
OB_FLOOR = 0.25


def load(split):
    return [np.load(DATA / split / f"{k}.npy", mmap_mode="r") for k in ("noisy", "clean", "ob")]


def batch(arrs, rng, n, crop):
    noisy, clean, ob = arrs
    idx = rng.integers(0, len(noisy), n)
    ys, xs = rng.integers(0, noisy.shape[1] - crop + 1, n), rng.integers(0, noisy.shape[2] - crop + 1, n)
    out = np.empty((3, n, 1, crop, crop), np.float32)
    for j, (i, y, x) in enumerate(zip(idx, ys, xs)):
        r, f = rng.integers(4), rng.integers(2)
        for k, a in enumerate((noisy, clean, ob)):
            p = np.rot90(a[i, y:y + crop, x:x + crop], r)
            out[k, j, 0] = p[:, ::-1] if f else p
    return [torch.from_numpy(o) for o in out]


def tloss(out, clean, ob):
    return (((out - clean) / ob.clamp_min(OB_FLOOR)) ** 2).mean()


@torch.no_grad()
def validate(model, val, n=None):
    model.eval()
    dev = next(model.parameters()).device
    noisy, clean, ob = val
    n = n or len(noisy)
    num = den = raw = 0.0
    for i in range(0, n, 16):
        x, c, o = (torch.from_numpy(np.ascontiguousarray(a[i:i + 16]))[:, None].to(dev) for a in (noisy, clean, ob))
        num += tloss(model(x).float(), c, o).item() * len(x)
        raw += tloss(x, c, o).item() * len(x)
        den += len(x)
    model.train()
    return num / den, raw / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--val_every", type=int, default=500)
    ap.add_argument("--out", default=str(HERE / "output" / "run"))
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr = [np.ascontiguousarray(x) for x in load("train")]      # into RAM (~13 GB)
    val = load("val")
    model = Dilated2d().to(dev)
    opt = torch.optim.Adam(model.parameters(), a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    step0, best = 0, np.inf
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step0, best = ck["step"], ck["best"]
    rng = np.random.default_rng(step0)
    log = open(out / "log.csv", "a", newline=""); w = csv.writer(log)
    if step0 == 0:
        w.writerow(["step", "train_loss", "val_loss", "val_loss_noisy_input", "lr", "sec"])
    t0, run = time.time(), []
    for step in range(step0 + 1, a.steps + 1):
        x, c, o = (t.to(dev) for t in batch(tr, rng, a.batch, a.crop))
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
            y = model(x)
        loss = tloss(y.float(), c, o)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        run.append(loss.item())
        if step % a.val_every == 0 or step == a.steps:
            vl, vraw = validate(model, val)
            w.writerow([step, np.mean(run), vl, vraw, sched.get_last_lr()[0], time.time() - t0]); log.flush()
            print(f"step {step}: train {np.mean(run):.3e}  val {vl:.3e} (noisy input {vraw:.3e})  "
                  f"{time.time() - t0:.0f} s", flush=True)
            run = []
            ck = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                      best=min(best, vl), args=vars(a))
            torch.save(ck, out / "last.pt")
            if vl < best:
                best = vl; torch.save(ck, out / "best.pt")


if __name__ == "__main__":
    main()
