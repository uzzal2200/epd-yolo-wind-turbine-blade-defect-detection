"""Dataset preparation utilities.

EPD-YOLO is evaluated on two datasets:

* **Primary dataset** (Zhao et al.) — 6 raw classes including a near-empty
  ``ff`` (fiber-failure) class with effectively no training support. This
  module rebuilds a clean 5-class copy of the dataset with ``ff`` dropped
  and the remaining class ids remapped to be contiguous.
* **Kaggle 2-class dataset** (``dirt`` / ``damage``) — used as the
  secondary / cross-dataset evaluation set; no class remap is needed.

Both datasets are expected in standard YOLO layout, i.e. an
``images/<split>/`` + ``labels/<split>/`` tree (or the ``Image/Label``
capitalized variant some of the original notebooks used — see
:func:`patch_image_label_capitalization`).
"""
import os
import shutil
from pathlib import Path

import ruamel.yaml

yaml = ruamel.yaml.YAML()


def patch_image_label_capitalization():
    """Make Ultralytics resolve labels when images live under ``Image/`` /
    ``image/`` / ``Images/`` instead of the standard lowercase ``images/``.

    Some of the raw dataset exports used by this project follow that
    capitalization. Call this once, before building an Ultralytics
    ``YOLO(...)`` / running training, if your dataset uses it.
    """
    import ultralytics.data.utils as data_utils

    def robust_img2label_paths(img_paths):
        label_paths = []
        for p in img_paths:
            for sa, sb in [
                (f"{os.sep}Image{os.sep}", f"{os.sep}Label{os.sep}"),
                (f"{os.sep}image{os.sep}", f"{os.sep}label{os.sep}"),
                (f"{os.sep}Images{os.sep}", f"{os.sep}Labels{os.sep}"),
                (f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"),
            ]:
                if sa in p:
                    p = sb.join(p.rsplit(sa, 1))
                    break
            label_paths.append(p.rsplit(".", 1)[0] + ".txt")
        return label_paths

    data_utils.img2label_paths = robust_img2label_paths


def _resolve(base, p):
    if p is None:
        return None
    return p if os.path.isabs(p) else os.path.join(base, p)


def _to_label_dir(img_dir):
    """``.../images/...`` -> ``.../labels/...`` at whichever path segment matches."""
    parts = img_dir.replace("/", os.sep).split(os.sep)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            parts[i] = "labels"
            return os.sep.join(parts)
    return os.path.join(os.path.dirname(img_dir), "labels")


def build_5class_dataset(src_yaml, remove_classes=("ff",), dest_suffix="_5cls"):
    """Rebuild ``src_yaml``'s dataset with ``remove_classes`` dropped and
    remaining class ids remapped to be contiguous, writing a new
    ``data.yaml`` alongside the copy.

    Images are hard-linked where possible (falling back to a copy) so this
    is cheap to re-run. Any label line referencing a removed class is
    dropped; images left with zero boxes after that become implicit
    background images.

    Args:
        src_yaml: path to the original dataset's ``data.yaml`` (the one
            that still has the class(es) in ``remove_classes``).
        remove_classes: class names to drop, e.g. ``("ff",)``.
        dest_suffix: suffix appended to the dataset root to build the new
            dataset directory, e.g. ``<root>_5cls``.

    Returns:
        Path to the newly written ``data.yaml``.
    """
    with open(src_yaml) as fp:
        src_data = yaml.load(fp)

    base = src_data.get("path", os.path.dirname(src_yaml))

    split_img_dirs = {}
    for key in ("train", "val", "test"):
        p = _resolve(base, src_data.get(key))
        if p and os.path.isdir(p):
            split_img_dirs[key] = p
        elif p:
            print(f"[!] '{key}' image folder not found, skipping: {p}")
    if not split_img_dirs:
        raise FileNotFoundError(f"No valid train/val/test image folders found under {base}")

    old_names = src_data["names"]
    if isinstance(old_names, dict):
        old_names = [old_names[i] for i in sorted(old_names, key=int)]

    remove_classes = set(remove_classes)
    new_names = [c for c in old_names if c not in remove_classes]
    old2new = {i: new_names.index(c) for i, c in enumerate(old_names) if c not in remove_classes}

    new_root = base.rstrip("\\/") + dest_suffix
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp")
    stats = {"images": 0, "kept_boxes": 0, "dropped_boxes": 0, "now_empty_images": 0, "labels_missing": 0}
    new_split_dirs = {}

    for split, s_img in split_img_dirs.items():
        s_lbl = _to_label_dir(s_img)
        d_img = os.path.join(new_root, split, "images")
        d_lbl = os.path.join(new_root, split, "labels")
        os.makedirs(d_img, exist_ok=True)
        os.makedirs(d_lbl, exist_ok=True)
        new_split_dirs[split] = d_img

        for fname in os.listdir(s_img):
            if not fname.lower().endswith(valid_exts):
                continue
            stats["images"] += 1

            sp, dp = os.path.join(s_img, fname), os.path.join(d_img, fname)
            if not os.path.exists(dp):
                try:
                    os.link(sp, dp)
                except OSError:
                    shutil.copy2(sp, dp)

            lbl_name = os.path.splitext(fname)[0] + ".txt"
            s_l = os.path.join(s_lbl, lbl_name) if os.path.isdir(s_lbl) else None
            if s_l is None:
                stats["labels_missing"] += 1

            new_lines, had_boxes = [], False
            if s_l and os.path.exists(s_l):
                with open(s_l) as f:
                    for line in f:
                        parts = line.strip().split()
                        if not parts:
                            continue
                        had_boxes = True
                        old_id = int(parts[0])
                        if old_id in old2new:
                            parts[0] = str(old2new[old_id])
                            new_lines.append(" ".join(parts))
                            stats["kept_boxes"] += 1
                        else:
                            stats["dropped_boxes"] += 1
            if had_boxes and not new_lines:
                stats["now_empty_images"] += 1
            with open(os.path.join(d_lbl, lbl_name), "w") as f:
                f.write("\n".join(new_lines) + ("\n" if new_lines else ""))

    if stats["images"] == 0:
        raise RuntimeError("No images were copied — check the train/val/test paths in src_yaml.")

    print(f"[+] Built {len(new_names)}-class dataset at: {new_root}")
    print(f"    images processed : {stats['images']}")
    print(f"    boxes kept       : {stats['kept_boxes']}")
    print(f"    boxes dropped    : {stats['dropped_boxes']} (classes removed: {sorted(remove_classes)})")
    print(f"    now-background images (all boxes removed): {stats['now_empty_images']}")
    if stats["labels_missing"]:
        print(f"    [!] {stats['labels_missing']} images had no matching labels/ folder found")

    new_data = {"path": new_root, "nc": len(new_names), "names": new_names}
    new_data.update(new_split_dirs)

    dest_yaml = os.path.join(new_root, "data.yaml")
    with open(dest_yaml, "w") as fp:
        yaml.dump(new_data, fp)
    return dest_yaml
