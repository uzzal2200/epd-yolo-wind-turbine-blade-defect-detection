"""Named hyperparameter presets, lifted directly from the experiment notebooks.

Three recipes were actually used across the project's runs:

* ``novel`` — the recipe EPD-YOLO itself was trained with on the primary
  dataset: plain SGD (Ultralytics default), a higher lr0 with a short
  warmup, mosaic disabled.
* ``augmented`` — the recipe used for the 6 baseline models on the
  **primary 5-class** dataset: Adam, a small lr0, dropout + weight decay,
  and a fuller augmentation policy (mosaic/mixup/affine/HSV jitter).
* ``default`` — the recipe used for the 6 baseline models on the
  **Kaggle 2-class** dataset: Ultralytics' own defaults, no overrides
  beyond epochs/imgsz (and, for the yolo26n baseline, a reduced lr0).

Pass the preset name to ``train.py --hp <name>``; override individual
values with the matching ``--train-kwargs key=value`` CLI flag.
"""

NOVEL = dict(
    lr0=0.03,
    close_mosaic=0,
    warmup_epochs=5,
)

AUGMENTED_BASELINE = dict(
    optimizer="Adam",
    lr0=0.00001,
    patience=15,
    dropout=0.15,
    weight_decay=0.001,
    mosaic=1.0,
    mixup=0.1,
    degrees=10,
    translate=0.15,
    scale=0.6,
    shear=5,
    hsv_h=0.02,
    hsv_s=0.8,
    hsv_v=0.5,
)

DEFAULT_BASELINE = dict()

PRESETS = {
    "novel": NOVEL,
    "augmented": AUGMENTED_BASELINE,
    "default": DEFAULT_BASELINE,
}


def get_preset(name):
    if name not in PRESETS:
        raise KeyError(f"Unknown hyperparameter preset '{name}'. Choices: {list(PRESETS)}")
    return dict(PRESETS[name])
