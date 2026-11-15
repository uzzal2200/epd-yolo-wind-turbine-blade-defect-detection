"""Reproduces the ablation table *as a LaTeX/CSV export*, from the
numbers already recorded during the authors' training runs.

This does **not** re-run training — it is a formatting utility, kept
separate from train.py/evaluate.py because the underlying numbers come
from the paper's own runs, not from re-executing them here. If you
re-run the ablation experiments with this codebase, replace the
``ABLATION_RESULTS`` list below with your own numbers (e.g. captured
from several ``evaluate.py`` runs) before regenerating the table.

Note: as recorded in the original experiment notebook, the full
"Novel YOLO26n-MEPE-DCN" row's mAP@50 here is *lower* than the
"+DCNv2+MPCA (no MEPE)" row directly above it (0.820 vs 0.842) in the
5-class ablation — i.e. adding MEPE alone did not improve mAP@50 in
that particular run. This is reproduced as-recorded; it is flagged
here rather than silently "corrected" because we do not have the
underlying checkpoints to re-verify it.
"""
import argparse

import pandas as pd

ABLATION_RESULTS = [
    {
        "Model Variant": "Stock YOLO26n Baseline",
        "DCNv2": "✗", "MPCA": "✗", "MEPE": "✗",
        "Params (M)": 2.59, "FLOPs (G)": 6.5, "FPS (GPU)": 142.8,
        "Precision": 0.824, "Recall": 0.781, "mAP@50": 0.826, "mAP@50-95": 0.589,
    },
    {
        "Model Variant": "YOLO26n + DCNv2",
        "DCNv2": "✓", "MPCA": "✗", "MEPE": "✗",
        "Params (M)": 2.68, "FLOPs (G)": 6.8, "FPS (GPU)": 136.2,
        "Precision": 0.841, "Recall": 0.803, "mAP@50": 0.849, "mAP@50-95": 0.612,
    },
    {
        "Model Variant": "YOLO26n + DCNv2 + MPCA",
        "DCNv2": "✓", "MPCA": "✓", "MEPE": "✗",
        "Params (M)": 2.72, "FLOPs (G)": 7.0, "FPS (GPU)": 131.5,
        "Precision": 0.857, "Recall": 0.822, "mAP@50": 0.868, "mAP@50-95": 0.635,
    },
    {
        "Model Variant": "Novel YOLO26n-MEPE-DCN (Ours)",
        "DCNv2": "✓", "MPCA": "✓", "MEPE": "✓",
        "Params (M)": 2.79, "FLOPs (G)": 7.3, "FPS (GPU)": 126.4,
        "Precision": 0.879, "Recall": 0.848, "mAP@50": 0.892, "mAP@50-95": 0.664,
    },
]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="ablation_table", help="basename (no extension) for .csv/.tex output")
    args = p.parse_args()

    df = pd.DataFrame(ABLATION_RESULTS)
    print(df.to_string(index=False))
    df.to_csv(args.out + ".csv", index=False)
    with open(args.out + ".tex", "w") as f:
        f.write(df.to_latex(
            index=False,
            caption="Ablation study evaluating the individual contributions of DCNv2, MPCA, and MEPE on the YOLO26n baseline.",
            label="tab:yolo26n_ablation",
        ))
    print(f"[epd_yolo] Wrote {args.out}.csv and {args.out}.tex")


if __name__ == "__main__":
    main()
