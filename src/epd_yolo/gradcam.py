"""Grad-CAM explainability for the trained detector.

.. important::
    The uploaded training notebooks did not contain a Grad-CAM
    implementation, even though the paper's methodology (Algorithm 1,
    Stage 4) describes one as part of the pipeline. This module is a
    new, from-scratch implementation added to make that stage of the
    pipeline runnable — it is **not** extracted from any notebook, and
    its output has not been checked against whatever produced the
    Grad-CAM figures in the paper. Treat it as a reference
    implementation to reproduce/replace that stage, not as a verified
    match.

Approach: a standard Grad-CAM, adapted to a YOLO detector by
backpropagating the summed objectness/class confidence of the model's
own detections (rather than a single classifier logit) to a chosen
intermediate layer, then weighting that layer's activations by the
global-average-pooled gradient — same mechanics as the original
Grad-CAM paper (Selvaraju et al., 2017), applied here to detector
confidence instead of classifier logits.
"""
import argparse

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .modules import register_epd_modules


class GradCAM:
    """Grad-CAM over one intermediate layer of an Ultralytics detection model.

    Args:
        yolo_model: an ``ultralytics.YOLO`` instance (already loaded with
            trained weights).
        target_layer: the ``nn.Module`` whose output activations/gradients
            to use. For EPD-YOLO, the MEPE output (P3-edge branch) or the
            last ``C3k2_DCN_MPCA`` block are natural choices since they
            sit directly on the paper's novel edge/attention path.
    """

    def __init__(self, yolo_model: YOLO, target_layer: torch.nn.Module):
        self.model = yolo_model.model
        self.model.eval()
        self.target_layer = target_layer
        self._activations = None
        self._gradients = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self._activations = out

    def _save_gradient(self, module, grad_in, grad_out):
        self._gradients = grad_out[0]

    def remove_hooks(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def __call__(self, x: torch.Tensor, conf_thres: float = 0.25) -> np.ndarray:
        """Returns a ``(H, W)`` float heatmap in ``[0, 1]`` for input ``x`` (1x3xHxW)."""
        self.model.zero_grad(set_to_none=True)
        preds = self.model(x)

        # Ultralytics' raw detect-head output: a tensor of shape
        # (batch, 4 + nc, num_anchors) for an end-to-end / single-output head,
        # or a tuple whose first element is that tensor.
        raw = preds[0] if isinstance(preds, (tuple, list)) else preds
        box_conf = raw[:, 4:, :]  # per-class scores across all anchors
        scores = box_conf.amax(dim=1)  # best class score per anchor
        mask = scores > conf_thres
        if mask.any():
            target = scores[mask].sum()
        else:
            # Nothing confidently detected: fall back to the single best anchor
            # so the backward pass still has something to flow through.
            target = scores.amax()
        target.backward()

        activations = self._activations.detach()
        gradients = self._gradients.detach()
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
        cam = cam[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy()


def run_gradcam(weights, image_path, layer_path="model.model[15]", out="gradcam.png", imgsz=640):
    """CLI-friendly wrapper: loads ``weights``, resolves ``layer_path`` by
    indexing into the Ultralytics model's ``.model`` ``nn.Sequential``
    (e.g. ``"15"`` for layer 15, the MEPE layer in ``epd_yolo26n.yaml``),
    runs Grad-CAM on ``image_path`` and saves an overlay to ``out``.
    """
    register_epd_modules()
    yolo = YOLO(weights)

    layer_idx = int(layer_path.strip().split("[")[-1].rstrip("]")) if "[" in layer_path else int(layer_path)
    target_layer = yolo.model.model[layer_idx]

    img_bgr = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (imgsz, imgsz))
    x = torch.from_numpy(img_resized).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    x.requires_grad_(True)

    cam_engine = GradCAM(yolo, target_layer)
    try:
        heatmap = cam_engine(x)
    finally:
        cam_engine.remove_hooks()

    heatmap_resized = cv2.resize(heatmap, (imgsz, imgsz))
    heatmap_u8 = np.uint8(255 * heatmap_resized)
    colored = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_resized, 0.55, colored, 0.45, 0)

    cv2.imwrite(out, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print(f"[epd_yolo] Saved Grad-CAM overlay to {out}")
    return overlay


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--layer", default="15", help="index into model.model[...] to hook (default: 15, the MEPE layer)")
    p.add_argument("--out", default="gradcam.png")
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()
    run_gradcam(args.weights, args.image, layer_path=args.layer, out=args.out, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
