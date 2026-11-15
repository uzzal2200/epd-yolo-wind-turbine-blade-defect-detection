"""CLI wrapper around epd_yolo.data.build_5class_dataset.

Example
-------
::

    python scripts/prepare_primary_dataset.py \\
        --src-yaml /path/to/raw_dataset/data.yaml \\
        --remove ff
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from epd_yolo.data import build_5class_dataset, patch_image_label_capitalization  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src-yaml", required=True, help="original dataset's data.yaml (still has the removed class)")
    p.add_argument("--remove", nargs="+", default=["ff"], help="class name(s) to drop")
    p.add_argument("--image-label-capitalized", action="store_true",
                    help="set if your dataset uses Image/Label (capitalized) instead of images/labels")
    args = p.parse_args()

    if args.image_label_capitalized:
        patch_image_label_capitalization()

    dest_yaml = build_5class_dataset(args.src_yaml, remove_classes=args.remove)
    print(f"[epd_yolo] New data.yaml ready at: {dest_yaml}")


if __name__ == "__main__":
    main()
