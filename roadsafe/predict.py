"""python -m roadsafe.predict photo.jpg   ->  prints hazards, saves photo_overlay.png (needs onnxruntime)."""
import argparse, json
import numpy as np
from PIL import Image

SIZE = 256


def severity(f):
    return "high" if f > .05 else "medium" if f > .015 else "low"


def analyze(prob):
    """prob: HxW pothole probabilities. Same rules as web/roadnet.js (left/center/right thirds)."""
    h, w = prob.shape
    hazards = []
    for k, name in enumerate(("left", "center", "right")):
        f = float((prob[:, k * w // 3:(k + 1) * w // 3] > .5).mean())
        if f > .004:
            hazards.append({"type": "pothole", "severity": severity(f), "where": name, "coverage": round(f, 4)})
    rank = {"low": 1, "medium": 2, "high": 3}
    top = max([rank[h_["severity"]] for h_ in hazards], default=0)
    return {"hazards": hazards, "road_risk": ["low", "low", "medium", "high"][top]}


def main():
    import onnxruntime as ort
    a = argparse.ArgumentParser()
    a.add_argument("image"); a.add_argument("--model", default="models/roadsafe.onnx")
    x = a.parse_args()
    s = ort.InferenceSession(x.model, providers=["CPUExecutionProvider"])
    im = Image.open(x.image).convert("RGB")
    t = (np.asarray(im.resize((SIZE, SIZE)), np.float32) / 255).transpose(2, 0, 1)[None]
    logits = s.run(None, {s.get_inputs()[0].name: t})[0][0, 0]
    prob = 1 / (1 + np.exp(-logits))
    print(json.dumps(analyze(prob), indent=2))
    base = np.asarray(im.resize((SIZE, SIZE)), np.float32)
    red = (prob > .5)[..., None] * np.array([255, 0, 0], np.float32)
    out = np.where((prob > .5)[..., None], .5 * base + .5 * red, base).astype(np.uint8)
    dst = x.image.rsplit(".", 1)[0] + "_overlay.png"; Image.fromarray(out).save(dst); print("saved", dst)


if __name__ == "__main__":
    main()
