"""Evaluate a trained Light-DehazeNet checkpoint on the RESIDE-6K test split.

Reports mean PSNR / SSIM of the dehazed output vs ground truth, and the same
metrics for the untouched hazy input as a baseline. Preprocessing matches
training (resize to 480x640, scale to [0, 1]).

Example:
    python3 evaluate.py --weights model.pth \
        --hazy ../../RESIDE-6K/test/hazy --gt ../../RESIDE-6K/test/GT
"""
import argparse
import csv
import json
import math
import os

import numpy as np
import torch
import torchvision
from PIL import Image

from lightdehazeNet import LightDehaze_Net


def mean(xs):
    return sum(xs) / len(xs)


def load_image(path, size):
    img = Image.open(path).convert("RGB").resize(size, Image.Resampling.LANCZOS)
    arr = np.asarray(img) / 255.0
    return torch.from_numpy(arr).float().permute(2, 0, 1)


def _pool(x, win=7):
    return torch.nn.functional.avg_pool2d(x.unsqueeze(0), win, 1).squeeze(0)


def metrics(a, b, win=7, k1=0.01, k2=0.03):
    """a, b: CHW float tensors in [0, 1]. Returns (PSNR dB, SSIM).

    SSIM uses the same defaults as scikit-image (7x7 uniform window, sample
    covariance, valid region only) but is computed in torch float64. NumPy-based
    versions gave wrong values on Python 3.14 + NumPy 1.26, so none is used here.
    """
    a = a.detach().clamp(0, 1).double()
    b = b.detach().clamp(0, 1).double()
    mse = float(((a - b) ** 2).mean())
    p = float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)
    ux, uy = _pool(a, win), _pool(b, win)
    k = (win * win) / (win * win - 1.0)
    vx = k * (_pool(a * a, win) - ux * ux)
    vy = k * (_pool(b * b, win) - uy * uy)
    vxy = k * (_pool(a * b, win) - ux * uy)
    c1, c2 = k1 ** 2, k2 ** 2
    s = float((((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux ** 2 + uy ** 2 + c1) * (vx + vy + c2))).mean())
    assert -1.0 - 1e-6 <= s <= 1.0 + 1e-6, f"SSIM out of range: {s}"
    return p, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="path to model.pth / Epoch30.pth")
    ap.add_argument("--hazy", required=True, help="folder of hazy test images")
    ap.add_argument("--gt", required=True, help="folder of ground-truth images (same file names)")
    ap.add_argument("--out", default="eval_results", help="output folder")
    ap.add_argument("--limit", type=int, default=0, help="only evaluate the first N images (0 = all)")
    ap.add_argument("--samples", type=int, default=8, help="how many before/after/GT strips to save")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=640)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LightDehaze_Net().to(device)
    state = torch.load(args.weights, map_location=device)
    state = {k.replace("module.", "", 1): v for k, v in state.items()}  # DataParallel-safe
    model.load_state_dict(state)
    model.eval()

    names = sorted(f for f in os.listdir(args.hazy) if f.lower().endswith((".jpg", ".png")))
    names = [n for n in names if os.path.exists(os.path.join(args.gt, n))]
    if args.limit:
        names = names[: args.limit]
    if not names:
        raise SystemExit("No matching hazy/GT file names found.")

    os.makedirs(os.path.join(args.out, "samples"), exist_ok=True)
    size = (args.width, args.height)
    rows = []
    with torch.no_grad():
        for i, n in enumerate(names, 1):
            hazy = load_image(os.path.join(args.hazy, n), size)
            gt = load_image(os.path.join(args.gt, n), size)
            out = model(hazy.unsqueeze(0).to(device)).squeeze(0).cpu()
            p, s = metrics(out, gt)
            p0, s0 = metrics(hazy, gt)
            rows.append((n, p, s, p0, s0))
            if i <= args.samples:
                strip = torch.stack([hazy, out.clamp(0, 1), gt])
                torchvision.utils.save_image(strip, os.path.join(args.out, "samples", f"{os.path.splitext(n)[0]}_hazy_dehazed_gt.jpg"))
            if i % 100 == 0 or i == len(names):
                print(f"[{i}/{len(names)}] running mean PSNR {mean([r[1] for r in rows]):.3f} SSIM {mean([r[2] for r in rows]):.4f}")

    with open(os.path.join(args.out, "per_image.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "psnr", "ssim", "hazy_psnr", "hazy_ssim"])
        w.writerows(rows)

    cols = list(zip(*[r[1:] for r in rows]))
    summary = {
        "images": len(rows),
        "weights": os.path.basename(args.weights),
        "dehazed": {"psnr_mean": mean(cols[0]), "ssim_mean": mean(cols[1])},
        "hazy_baseline": {"psnr_mean": mean(cols[2]), "ssim_mean": mean(cols[3])},
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
