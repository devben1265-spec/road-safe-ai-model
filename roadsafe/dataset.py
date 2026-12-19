import glob, os, random
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


class SegData(Dataset):
    """Reads data/images/*.jpg and data/masks/*.png made by roadsafe.prep. Scaling: RGB / 255, no mean/std."""

    def __init__(self, root, train, size=256):
        self.root, self.train, self.size = root, train, size
        self.files = sorted(glob.glob(os.path.join(root, "images", "*.jpg")))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        S, p = self.size, self.files[i]
        stem = os.path.splitext(os.path.basename(p))[0]
        x = torch.from_numpy(np.asarray(Image.open(p).convert("RGB").resize((S, S)), np.float32) / 255).permute(2, 0, 1)
        m = Image.open(os.path.join(self.root, "masks", stem + ".png")).convert("L").resize((S, S), Image.NEAREST)
        y = torch.from_numpy((np.asarray(m) > 127).astype(np.float32))[None]
        if self.train:
            if random.random() < .5:
                x, y = x.flip(2), y.flip(2)
            x = (x * random.uniform(.6, 1.4) + random.uniform(-.15, .15)).clamp(0, 1)
            if random.random() < .5:
                c = int(S * random.uniform(.6, 1)); a, b = random.randint(0, S - c), random.randint(0, S - c)
                x = F.interpolate(x[None, :, a:a + c, b:b + c], size=(S, S), mode="bilinear")[0]
                y = F.interpolate(y[None, :, a:a + c, b:b + c], size=(S, S), mode="nearest")[0]
        return x, y
