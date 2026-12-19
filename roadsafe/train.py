"""python -m roadsafe.train --data data --epochs 60   (run roadsafe.prep first)"""
import argparse, os, random
import numpy as np, torch
from torch.utils.data import DataLoader, Subset
from .dataset import SegData
from .export import export_onnx
from .model import RoadNet, loss_fn


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data"); a.add_argument("--out", default="runs")
    a.add_argument("--epochs", type=int, default=60); a.add_argument("--bs", type=int, default=16)
    a.add_argument("--lr", type=float, default=2e-3); a.add_argument("--size", type=int, default=256)
    a.add_argument("--workers", type=int, default=2); a.add_argument("--seed", type=int, default=0)
    x = a.parse_args()
    random.seed(x.seed); torch.manual_seed(x.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; print("device:", dev)
    n = len(SegData(x.data, False, x.size))
    if n == 0:
        raise SystemExit(f"No data in {x.data}/images. Run: python -m roadsafe.prep --src <raw dataset> --out {x.data}")
    idx = list(range(n)); random.Random(x.seed).shuffle(idx); nv = max(1, n // 10)
    tl = DataLoader(Subset(SegData(x.data, True, x.size), idx[nv:]), x.bs, shuffle=True, num_workers=x.workers, drop_last=True)
    vl = DataLoader(Subset(SegData(x.data, False, x.size), idx[:nv]), x.bs)
    m = RoadNet().to(dev)
    opt = torch.optim.AdamW(m.parameters(), x.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, x.lr, total_steps=x.epochs * len(tl))
    os.makedirs(x.out, exist_ok=True); best = -1
    for ep in range(x.epochs):
        m.train()
        for xb, yb in tl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad(); loss_fn(m(xb), yb).backward(); opt.step(); sch.step()
        m.eval(); iou = []
        with torch.no_grad():
            for xb, yb in vl:
                p = (torch.sigmoid(m(xb.to(dev))) > .5).float().cpu()
                u = ((p + yb) > 0).float().sum((1, 2, 3))
                iou += torch.where(u > 0, (p * yb).sum((1, 2, 3)) / u.clamp(min=1), torch.ones_like(u)).tolist()
        v = float(np.mean(iou)); print(f"epoch {ep + 1}/{x.epochs}  val IoU {v:.3f}")
        if v > best:
            best = v; torch.save(m.state_dict(), os.path.join(x.out, "best.pt"))
    m.load_state_dict(torch.load(os.path.join(x.out, "best.pt"), map_location="cpu"))
    os.makedirs("models", exist_ok=True); export_onnx(m, "models/roadsafe.onnx", x.size)
    print(f"done. best val IoU {best:.3f}")


if __name__ == "__main__":
    main()
