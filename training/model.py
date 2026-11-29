"""R6 architecture (n2nni `Dilated2d`): residual 2D CNN with dilated 3x3 convs,
64 channels, dilations 1-2-4-8-16-8-4-2-1, ~333 k parameters, receptive field 97 px.
Here trained supervised (noisy -> clean) instead of Noise2Noise."""
import torch
import torch.nn as nn

ACT = nn.ReLU


def _kaiming(c):
    nn.init.kaiming_normal_(c.weight, nonlinearity="relu"); nn.init.zeros_(c.bias); return c


def _zero(c):
    nn.init.zeros_(c.weight); nn.init.zeros_(c.bias); return c


class Dilated2d(nn.Module):
    def __init__(self, ch=64, dilations=(1, 2, 4, 8, 16, 8, 4, 2, 1)):
        super().__init__()
        mods = [_kaiming(nn.Conv2d(1, ch, 3, padding=1)), ACT()]
        for d in dilations:
            mods += [_kaiming(nn.Conv2d(ch, ch, 3, padding=d, dilation=d)), ACT()]
        mods += [_zero(nn.Conv2d(ch, 1, 3, padding=1))]
        self.body = nn.Sequential(*mods)
        self.halo = 2 + sum(dilations)

    def forward(self, x):
        return x - self.body(x)


@torch.no_grad()
def denoise(model, img, tile=512, tta=8):
    """Full image (H, W) numpy in network units -> denoised numpy. Tiled with the
    receptive-field halo; optional 8-fold rot/flip averaging (as R6)."""
    import numpy as np
    model.eval()
    dev = next(model.parameters()).device
    h, w = img.shape
    pad = model.halo
    x = np.pad(img, pad, mode="reflect").astype(np.float32)
    out = np.zeros((h, w), np.float32)
    for y in range(0, h, tile):
        for x0 in range(0, w, tile):
            th, tw = min(tile, h - y), min(tile, w - x0)
            t = torch.from_numpy(x[y:y + th + 2 * pad, x0:x0 + tw + 2 * pad].copy())[None, None].to(dev)
            acc = 0
            for k in range(tta):
                r, f = k % 4, k >= 4
                a = torch.rot90(t, r, (2, 3)); a = torch.flip(a, (3,)) if f else a
                o = model(a).float()
                o = torch.flip(o, (3,)) if f else o; o = torch.rot90(o, -r, (2, 3))
                acc = acc + o
            out[y:y + th, x0:x0 + tw] = (acc / tta)[0, 0, pad:pad + th, pad:pad + tw].cpu().numpy()
    return out
