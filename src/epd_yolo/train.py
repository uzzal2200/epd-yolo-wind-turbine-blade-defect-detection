"""Training entry point for EPD-YOLO and the six comparison baselines.

Examples
--------
Train EPD-YOLO on the primary 5-class dataset::

    python -m epd_yolo.train \\
        --model epd_yolo26n \\
        --data configs/data/primary_5cls.yaml \\
        --hp novel --epochs 100 --batch 16 --device 0 \\
        --project runs/epd_yolo26n --name primary

Train a baseline (e.g. YOLOv8n) on the Kaggle 2-class set::

    python -m epd_yolo.train \\
        --model yolov8n \\
        --data configs/data/kaggle_2cls.yaml \\
        --hp default --epochs 100 --imgsz 640 \\
        --project runs/yolov8n --name kaggle
"""
import argparse
import os
from pathlib import Path

import yaml
from ultralytics import YOLO

from .hyperparams import get_preset
from .modules import register_epd_modules

THIS_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = THIS_DIR.parent.parent / "configs"

BASELINE_WEIGHTS = {
    "yolov5n": "yolov5n.pt",
    "yolov8n": "yolov8n.pt",
    "yolov10n": "yolov10n.pt",
    "yolov11n": "yolo11n.pt",
    "yolov12n": "yolo12n.pt",
    "yolo26n": "yolo26n.pt",
}


def _nc_and_names_from_data_yaml(data_yaml_path):
    with open(data_yaml_path) as f:
        data = yaml.safe_load(f)
    return data["nc"], data["names"]


def load_pretrained(model, weights):
    """Copy COCO weights, shifting stock layer indices >= 15 by +2.

    EPD-YOLO inserts two layers (lateral conv, MEPE) before stock layer 15, so
    a plain key match would miss the later neck layers and the detection head.
    Raises if the weights cannot be loaded (no silent from-scratch training).
    """
    source = YOLO(weights).model.float().state_dict()
    target = model.model.state_dict()
    matched = {}
    for key, value in source.items():
        parts = key.split(".")
        if int(parts[1]) >= 15:
            parts[1] = str(int(parts[1]) + 2)
        new_key = ".".join(parts)
        if new_key in target and target[new_key].shape == value.shape:
            matched[new_key] = value
    model.model.load_state_dict(matched, strict=False)
    model.ckpt = {"model": model.model}  # makes .train() keep these weights
    print(f"[epd_yolo] Transferred {len(matched)}/{len(target)} tensors from {weights}")


def build_model(model_key: str, data_yaml_path: str, work_dir: str = ".") -> YOLO:
    """Construct a (randomly-initialized-head, pretrained-backbone) YOLO model.

    For ``model_key == "epd_yolo26n"`` this registers the custom modules,
    patches ``nc`` into ``configs/model/epd_yolo26n.yaml``, builds the
    model from that YAML, then loads pretrained ``yolo26n.pt`` weights
    into the matching layers. For a baseline key it simply loads the
    stock pretrained checkpoint (Ultralytics will reshape the detection
    head to the dataset's class count automatically).
    """
    if model_key == "epd_yolo26n":
        register_epd_modules()
        nc, _ = _nc_and_names_from_data_yaml(data_yaml_path)

        arch_yaml = CONFIGS_DIR / "model" / "epd_yolo26n.yaml"
        with open(arch_yaml) as f:
            arch_text = f.read()
        arch_text = arch_text.replace("nc: 80", f"nc: {nc}", 1)

        patched_path = os.path.join(work_dir, "epd_yolo26n_patched.yaml")
        with open(patched_path, "w") as f:
            f.write(arch_text)

        model = YOLO(patched_path)
        load_pretrained(model, "yolo26n.pt")
        return model

    if model_key not in BASELINE_WEIGHTS:
        raise ValueError(f"Unknown --model '{model_key}'. Choices: epd_yolo26n, {list(BASELINE_WEIGHTS)}")
    return YOLO(BASELINE_WEIGHTS[model_key])


def parse_kv_overrides(pairs):
    """Parse a list of ``key=value`` strings into a kwargs dict, coercing
    ints/floats/bools where possible."""
    out = {}
    for pair in pairs or []:
        key, _, value = pair.partition("=")
        if value.lower() in ("true", "false"):
            out[key] = value.lower() == "true"
        else:
            try:
                out[key] = int(value)
            except ValueError:
                try:
                    out[key] = float(value)
                except ValueError:
                    out[key] = value
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="epd_yolo26n, or one of: " + ", ".join(BASELINE_WEIGHTS))
    p.add_argument("--data", required=True, help="path to a data.yaml (see configs/data/)")
    p.add_argument("--hp", default="paper", choices=["paper"],
                    help="named hyperparameter preset (see hyperparams.py)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="exp")
    p.add_argument("--train-kwargs", nargs="*", default=[],
                    help="extra model.train(...) overrides as key=value, e.g. patience=30 lr0=0.01")
    args = p.parse_args()

    train_kwargs = get_preset(args.hp)
    train_kwargs.update(parse_kv_overrides(args.train_kwargs))
    train_kwargs.update(dict(
        data=args.data,
        seed=args.seed,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
    ))
    if args.device is not None:
        train_kwargs["device"] = args.device

    model = build_model(args.model, args.data, work_dir=args.project)

    print(f"[epd_yolo] Training '{args.model}' with preset '{args.hp}':")
    for k, v in sorted(train_kwargs.items()):
        print(f"    {k} = {v}")

    model.train(**train_kwargs)
    print(f"[epd_yolo] Done. Weights under: {os.path.join(args.project, args.name, 'weights')}")


if __name__ == "__main__":
    main()
