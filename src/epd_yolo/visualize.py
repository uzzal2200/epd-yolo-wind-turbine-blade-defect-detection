"""MEPE edge-response visualization.

Shows what the MEPE module's internal 4-directional gradient bank
responds to on a given image: input, gradient-energy heatmap, and an
overlay. This visualizes the *edge-perception* mechanism itself (a
standalone ``MEPE`` instance run on the raw image), not a trained
model's saliency map — see ``gradcam.py`` for the latter.

Example
-------
::

    python -m epd_yolo.visualize --image path/to/image.jpg --out mepe_edge.png
"""
import argparse

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from .modules import MEPE


def visualize_mepe_edge_response(img_path, out_path="mepe_edge_visualization.png", imgsz=640):
    orig_img = cv2.imread(img_path)
    if orig_img is None:
        raise FileNotFoundError(img_path)
    img_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (imgsz, imgsz))

    x = torch.from_numpy(img_resized).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    mepe_layer = MEPE(c1=3, c2=3)
    with torch.no_grad():
        grads = mepe_layer.edge_response(x)
        edge_mag = torch.sqrt(torch.sum(grads ** 2, dim=1, keepdim=True) + 1e-6)
        edge_map = edge_mag.squeeze().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=150)
    axes[0].imshow(img_resized)
    axes[0].set_title("Input", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    im = axes[1].imshow(edge_map, cmap="magma")
    axes[1].set_title("MEPE 4-Directional Gradient Energy", fontsize=11, fontweight="bold")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    norm_edge = (edge_map - edge_map.min()) / (edge_map.max() - edge_map.min() + 1e-6)
    heatmap = cv2.applyColorMap(np.uint8(255 * norm_edge), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_resized, 0.6, heatmap, 0.4, 0)

    axes[2].imshow(overlay)
    axes[2].set_title("Edge-Response Overlay", fontsize=11, fontweight="bold")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    print(f"[epd_yolo] Saved {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="mepe_edge_visualization.png")
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()
    visualize_mepe_edge_response(args.image, out_path=args.out, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
