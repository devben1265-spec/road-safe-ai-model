# ===== RoadSafe AI: train your own pothole model on Kaggle (one cell, run top to bottom) =====
# Kaggle setup: Add Input (+) -> your pothole dataset | Settings -> Accelerator: GPU T4 | then Run.
# Works with datasets that have MASKS (png) or YOLO box/polygon .txt labels. It finds them by itself.
import os, glob, random, shutil
import numpy as np
from PIL import Image, ImageDraw

ROOT, WORK, S = "/kaggle/input", "/kaggle/working", 256
EPOCHS, BS, MAX_IMAGES = 60, 16, 6000          # lower EPOCHS to 5 for a quick test run
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
MASK_WORDS = ("mask", "label", "annot", "segm", "gt")

# ---------- 1. find the data and build data/images + data/masks (256x256) ----------
def prepare():
    imgs, masks, txts = [], {}, {}
    for dp, _, fs in os.walk(ROOT):
        for f in fs:
            p, stem, ext = os.path.join(dp, f), os.path.splitext(f)[0], os.path.splitext(f)[1].lower()
            low = p.lower().replace(ROOT, "")
            if ext in IMG_EXT:
                if any(w in low for w in MASK_WORDS) and "image" not in os.path.basename(dp).lower():
                    for suf in ("_mask", "-mask", "_label", "_gt", "_seg"): stem = stem.replace(suf, "")
                    masks[stem] = p
                else: imgs.append(p)
            elif ext == ".txt" and "label" in low: txts[stem] = p
    print(f"found {len(imgs)} images | {len(masks)} mask files | {len(txts)} label .txt files")
    out_i, out_m = f"{WORK}/data/images", f"{WORK}/data/masks"
    shutil.rmtree(f"{WORK}/data", ignore_errors=True); os.makedirs(out_i); os.makedirs(out_m)
    random.seed(0); random.shuffle(imgs); n = 0
    for p in imgs:
        if n >= MAX_IMAGES: break
        stem = os.path.splitext(os.path.basename(p))[0]
        try: im = Image.open(p).convert("RGB")
        except Exception: continue
        W, H = im.size; mk = Image.new("L", (W, H), 0)
        if stem in masks:
            try: mk = Image.open(masks[stem]).convert("L").resize((W, H), Image.NEAREST).point(lambda v: 255 if v > 0 else 0)
            except Exception: continue
        elif stem in txts:                      # YOLO format: class cx cy w h   or   class x1 y1 x2 y2 ... (polygon)
            d = ImageDraw.Draw(mk)
            for line in open(txts[stem]).read().strip().splitlines():
                v = line.split()
                if len(v) == 5:
                    cx, cy, w, h = map(float, v[1:]); d.rectangle([(cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H], fill=255)
                elif len(v) >= 7:
                    c = list(map(float, v[1:])); d.polygon([(c[k]*W, c[k+1]*H) for k in range(0, len(c)-1, 2)], fill=255)
        else: continue                          # image with no label info: skip it
        im.resize((S, S), Image.BILINEAR).save(f"{out_i}/{n:05d}.jpg", quality=95)
        mk.resize((S, S), Image.NEAREST).save(f"{out_m}/{n:05d}.png"); n += 1
    if n == 0:
        top = sorted(os.listdir(ROOT)) if os.path.exists(ROOT) else "NO /kaggle/input FOLDER"
        raise SystemExit(f"No image+label pairs found. Inputs attached: {top}. Add a pothole dataset with masks or YOLO labels.")
    pos = sum(np.asarray(Image.open(p)).max() > 0 for p in glob.glob(f"{out_m}/*.png")[:500])
    print(f"built {n} training pairs (about {pos} of the first 500 contain a pothole)")
    return n
N = prepare()

# ---------- 2. model + training (from scratch, no pretrained weights) ----------
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
dev = "cuda" if torch.cuda.is_available() else "cpu"; print("device:", dev)

class Data(Dataset):
    def __init__(self, train):
        self.train = train; self.files = sorted(glob.glob(f"{WORK}/data/images/*.jpg"))
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        p = self.files[i]; stem = os.path.splitext(os.path.basename(p))[0]
        x = torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), np.float32) / 255).permute(2, 0, 1)
        y = torch.from_numpy((np.asarray(Image.open(f"{WORK}/data/masks/{stem}.png")) > 127).astype(np.float32))[None]
        if self.train:
            if random.random() < .5: x, y = x.flip(2), y.flip(2)
            x = (x * random.uniform(.6, 1.4) + random.uniform(-.15, .15)).clamp(0, 1)
            if random.random() < .5:
                c = int(S * random.uniform(.6, 1)); a, b = random.randint(0, S-c), random.randint(0, S-c)
                x = F.interpolate(x[None, :, a:a+c, b:b+c], size=(S, S), mode="bilinear")[0]
                y = F.interpolate(y[None, :, a:a+c, b:b+c], size=(S, S), mode="nearest")[0]
        return x, y

def block(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                                      nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
class RoadNet(nn.Module):
    def __init__(s, c=(16, 32, 64, 128)):
        super().__init__()
        s.e = nn.ModuleList([block(3, c[0]), block(c[0], c[1]), block(c[1], c[2])]); s.mid = block(c[2], c[3])
        s.up = nn.ModuleList([nn.ConvTranspose2d(c[3], c[2], 2, 2), nn.ConvTranspose2d(c[2], c[1], 2, 2), nn.ConvTranspose2d(c[1], c[0], 2, 2)])
        s.d = nn.ModuleList([block(c[2]*2, c[2]), block(c[1]*2, c[1]), block(c[0]*2, c[0])]); s.out = nn.Conv2d(c[0], 1, 1)
    def forward(s, x):
        sk = []
        for e in s.e: x = e(x); sk.append(x); x = F.max_pool2d(x, 2)
        x = s.mid(x)
        for u, d in zip(s.up, s.d): x = d(torch.cat([u(x), sk.pop()], 1))
        return s.out(x)

def loss_fn(p, y):
    pr = torch.sigmoid(p); i = (pr*y).sum((1, 2, 3))
    return F.binary_cross_entropy_with_logits(p, y) + (1 - (2*i + 1) / (pr.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)).mean()

idx = list(range(N)); random.Random(0).shuffle(idx); nv = max(1, N // 10)
tl = DataLoader(Subset(Data(True), idx[nv:]), BS, shuffle=True, num_workers=2, drop_last=True)
vl = DataLoader(Subset(Data(False), idx[:nv]), BS)
m = RoadNet().to(dev); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=EPOCHS * len(tl)); best = -1
for ep in range(EPOCHS):
    m.train()
    for x, y in tl:
        x, y = x.to(dev), y.to(dev); opt.zero_grad(); loss_fn(m(x), y).backward(); opt.step(); sch.step()
    m.eval(); iou = []
    with torch.no_grad():
        for x, y in vl:
            p = (torch.sigmoid(m(x.to(dev))) > .5).float().cpu()
            u = ((p + y) > 0).float().sum((1, 2, 3)); iou += torch.where(u > 0, (p*y).sum((1, 2, 3)) / u.clamp(min=1), torch.ones_like(u)).tolist()
    v = float(np.mean(iou)); print(f"epoch {ep+1}/{EPOCHS}  val IoU {v:.3f}")
    if v > best: best = v; torch.save(m.state_dict(), f"{WORK}/best.pt")

# ---------- 3. export for the website ----------
m.load_state_dict(torch.load(f"{WORK}/best.pt")); m.eval().cpu()
os.makedirs(f"{WORK}/model", exist_ok=True); path = f"{WORK}/model/roadsafe.onnx"
dummy = torch.zeros(1, 3, S, S)
try: torch.onnx.export(m, dummy, path, input_names=["input"], output_names=["mask"], opset_version=17, dynamo=False)
except TypeError: torch.onnx.export(m, dummy, path, input_names=["input"], output_names=["mask"], opset_version=17)
print(f"\nDONE. Best val IoU {best:.3f}. Download {path} from the Output tab (right side, /kaggle/working/model/).")
