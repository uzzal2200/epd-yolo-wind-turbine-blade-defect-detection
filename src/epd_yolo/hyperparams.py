"""One training recipe for EVERY model (paper Table 4)."""

PAPER = dict(
    optimizer="SGD",   # explicit: "auto" would silently override lr0
    lr0=0.01,
    lrf=0.01,          # final lr = lr0 * lrf = 0.0001
    cos_lr=True,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    mosaic=1.0,
    close_mosaic=10,   # mosaic is off for the last 10 epochs: state this in Table 4
    flipud=0.5,
    fliplr=0.5,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    scale=0.5,
    translate=0.1,
    patience=0,        # no early stopping
    deterministic=True,
)

PRESETS = {"paper": PAPER}


def get_preset(name):
    if name not in PRESETS:
        raise KeyError(f"Unknown preset '{name}'. Choices: {list(PRESETS)}")
    return dict(PRESETS[name])
