import argparse, torch
from .model import RoadNet


def export_onnx(model, path, size=256):
    model.eval().cpu()
    dummy = torch.zeros(1, 3, size, size)
    kw = dict(input_names=["input"], output_names=["mask"], opset_version=17)
    try:
        torch.onnx.export(model, dummy, path, dynamo=False, **kw)   # newer PyTorch
    except TypeError:
        torch.onnx.export(model, dummy, path, **kw)                 # older PyTorch
    print("saved", path)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--weights", default="runs/best.pt"); a.add_argument("--out", default="models/roadsafe.onnx")
    a.add_argument("--size", type=int, default=256)
    x = a.parse_args()
    m = RoadNet(); m.load_state_dict(torch.load(x.weights, map_location="cpu"))
    export_onnx(m, x.out, x.size)
