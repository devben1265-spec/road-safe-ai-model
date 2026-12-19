"""Turn a raw dataset (mask images OR YOLO box/polygon .txt labels) into data/images + data/masks at SxS.
No torch needed here. Photos with an empty label file are kept as no-pothole examples."""
import os, random, shutil
from PIL import Image, ImageDraw

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
MASK_WORDS = ("mask", "label", "annot", "segm", "gt")


def prepare(src, out, size=256, max_images=6000, seed=0):
    imgs, masks, txts = [], {}, {}
    for dp, _, files in os.walk(src):
        for f in files:
            p = os.path.join(dp, f)
            stem, ext = os.path.splitext(f)[0], os.path.splitext(f)[1].lower()
            low = p.lower().replace(src.lower(), "")
            if ext in IMG_EXT:
                if any(w in low for w in MASK_WORDS) and "image" not in os.path.basename(dp).lower():
                    for suf in ("_mask", "-mask", "_label", "_gt", "_seg"):
                        stem = stem.replace(suf, "")
                    masks[stem] = p
                else:
                    imgs.append(p)
            elif ext == ".txt" and "label" in low:
                txts[stem] = p
    print(f"found {len(imgs)} images | {len(masks)} mask files | {len(txts)} label .txt files")
    oi, om = os.path.join(out, "images"), os.path.join(out, "masks")
    shutil.rmtree(out, ignore_errors=True); os.makedirs(oi); os.makedirs(om)
    random.Random(seed).shuffle(imgs)
    n = 0
    for p in imgs:
        if n >= max_images:
            break
        stem = os.path.splitext(os.path.basename(p))[0]
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            continue
        W, H = im.size
        mk = Image.new("L", (W, H), 0)
        if stem in masks:
            try:
                mk = Image.open(masks[stem]).convert("L").resize((W, H), Image.NEAREST).point(lambda v: 255 if v > 0 else 0)
            except Exception:
                continue
        elif stem in txts:  # YOLO: "cls cx cy w h" or polygon "cls x1 y1 x2 y2 ..."
            d = ImageDraw.Draw(mk)
            for line in open(txts[stem]).read().strip().splitlines():
                v = line.split()
                if len(v) == 5:
                    cx, cy, w, h = map(float, v[1:])
                    d.rectangle([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], fill=255)
                elif len(v) >= 7:
                    c = list(map(float, v[1:]))
                    d.polygon([(c[k] * W, c[k + 1] * H) for k in range(0, len(c) - 1, 2)], fill=255)
        else:
            continue
        im.resize((size, size), Image.BILINEAR).save(os.path.join(oi, f"{n:05d}.jpg"), quality=95)
        mk.resize((size, size), Image.NEAREST).save(os.path.join(om, f"{n:05d}.png"))
        n += 1
    if n == 0:
        raise SystemExit(f"No image+label pairs found under {src}. Need masks or YOLO .txt labels.")
    print(f"built {n} training pairs in {out}")
    return n


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--src", required=True); a.add_argument("--out", default="data")
    a.add_argument("--size", type=int, default=256); a.add_argument("--max-images", type=int, default=6000)
    x = a.parse_args(); prepare(x.src, x.out, x.size, x.max_images)
