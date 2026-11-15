"""Run inference and save a labeled prediction grid.

Example
-------
::

    python -m epd_yolo.predict \\
        --weights runs/epd_yolo26n/primary/weights/best.pt \\
        --source path/to/test/images --n 6 --out predictions.png
"""
import argparse
import os

import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

from .modules import register_epd_modules


def predict_grid(weights, source_dir, n=6, conf=0.25, iou=0.45, out="predictions.png"):
    register_epd_modules()
    model = YOLO(weights)

    images = sorted(
        os.path.join(source_dir, f) for f in os.listdir(source_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    )[:n]
    if not images:
        raise FileNotFoundError(f"No images found under {source_dir}")

    preds = model.predict(source=images, conf=conf, iou=iou, save=False)

    cols = min(3, len(preds))
    rows = (len(preds) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows), dpi=150)
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for i, res in enumerate(preds):
        img_rgb = cv2.cvtColor(res.plot(line_width=2, font_size=1), cv2.COLOR_BGR2RGB)
        axes[i].imshow(img_rgb)
        axes[i].set_title(f"Sample {i + 1}: {os.path.basename(res.path)}", fontsize=9)
        axes[i].axis("off")
    for j in range(len(preds), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(out, dpi=300)
    print(f"[epd_yolo] Saved prediction grid to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--source", required=True, help="folder of images")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--out", default="predictions.png")
    args = p.parse_args()
    predict_grid(args.weights, args.source, n=args.n, conf=args.conf, iou=args.iou, out=args.out)


if __name__ == "__main__":
    main()
