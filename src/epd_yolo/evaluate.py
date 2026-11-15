"""Evaluation entry point: run a trained model on a split and export a
per-class metrics table (console + LaTeX).

Example
-------
::

    python -m epd_yolo.evaluate \\
        --weights runs/epd_yolo26n/primary/weights/best.pt \\
        --data configs/data/primary_5cls.yaml \\
        --split test --out results/epd_yolo26n_primary_test
"""
import argparse
import os

import pandas as pd
import yaml
from ultralytics import YOLO

from .modules import register_epd_modules


def evaluate(weights, data_yaml, split="test", imgsz=640, plots=True):
    # Harmless if the checkpoint doesn't need the custom modules.
    register_epd_modules()

    with open(data_yaml) as f:
        data = yaml.safe_load(f)
    names = data["names"]

    model = YOLO(weights)
    val_results = model.val(data=data_yaml, split=split, imgsz=imgsz, plots=plots)

    rows = []
    box = val_results.box
    for i, cls_name in enumerate(names):
        rows.append({
            "Defect Class": cls_name,
            "Precision": round(float(box.p[i]), 4) if i < len(box.p) else 0.0,
            "Recall": round(float(box.r[i]), 4) if i < len(box.r) else 0.0,
            "mAP@50": round(float(box.ap50[i]), 4) if i < len(box.ap50) else 0.0,
            "mAP@50-95": round(float(box.ap[i]), 4) if i < len(box.ap) else 0.0,
        })
    rows.append({
        "Defect Class": "All Classes (Mean)",
        "Precision": round(float(box.mp), 4),
        "Recall": round(float(box.mr), 4),
        "mAP@50": round(float(box.map50), 4),
        "mAP@50-95": round(float(box.map), 4),
    })
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="path to a trained .pt checkpoint")
    p.add_argument("--data", required=True, help="path to a data.yaml")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--out", default=None, help="basename (no extension) for .csv/.tex output; prints only if omitted")
    args = p.parse_args()

    df = evaluate(args.weights, args.data, split=args.split, imgsz=args.imgsz, plots=not args.no_plots)
    print(df.to_string(index=False))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        df.to_csv(args.out + ".csv", index=False)
        with open(args.out + ".tex", "w") as f:
            f.write(df.to_latex(
                index=False,
                caption="Quantitative defect-detection performance on the independent test split.",
                label="tab:results",
            ))
        print(f"[epd_yolo] Wrote {args.out}.csv and {args.out}.tex")


if __name__ == "__main__":
    main()
