import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2
import numpy as np
from pathlib import Path

from utils import make_crops
from stitch.analyze import Segmentation


IMAGES_DIR = Path(r"C:\Users\k2.efimov\scripts\rfx_leathher\data\final\o1\images\stitch_view")
LINES_MASK_DIR = Path(r"C:\Users\k2.efimov\scripts\rfx_leathher\data\final\o1\images\stitch_view_lines_mask")
OUT_DIR = Path(r"C:\Users\k2.efimov\scripts\rfx_leathher\data\final\o1\images\stitch_crops_dataset")

CROP_SIZE = 224
INTERSECTION = 0.9


def get_crop_boxes(seg, img):
    # same mask computation as in Segmentation.process / refine_stitch
    mask = seg.leather_detail_model.process(img)
    mask_obj = mask > 0
    mask_stitch_raw = mask == 2

    seg.set_roi(mask_obj)

    height, width = img.shape[:2]
    rx0, ry0, rx1, ry1 = seg.roi
    x0, x1 = int(round(rx0 * width)), int(round(rx1 * width))
    y0, y1 = int(round(ry0 * height)), int(round(ry1 * height))

    img_roi = img[y0:y1, x0:x1]
    mask_roi = mask_stitch_raw[y0:y1, x0:x1]

    boxes = make_crops(img_roi, mask_roi, CROP_SIZE, INTERSECTION)

    # ROI-local -> global coordinates
    return [(x0 + bx0, y0 + by0, x0 + bx1, y0 + by1) for bx0, by0, bx1, by1 in boxes]


def main():
    (OUT_DIR / "images").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "masks").mkdir(parents=True, exist_ok=True)

    seg = Segmentation()

    paths = sorted(IMAGES_DIR.glob("*.png"))
    print("images:", len(paths))

    total = 0
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"SKIP (cannot read): {p.name}")
            continue

        lines_mask = cv2.imread(str(LINES_MASK_DIR / p.name), cv2.IMREAD_GRAYSCALE)
        if lines_mask is None:
            print(f"SKIP (no lines mask): {p.name}")
            continue

        boxes = get_crop_boxes(seg, img)
        if not boxes:
            print(f"no crops: {p.name}")
            continue

        stem = p.stem
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            img_crop = img[y0:y1, x0:x1]
            mask_crop = lines_mask[y0:y1, x0:x1]

            name = f"{stem}__{i:06d}.png"
            cv2.imwrite(str(OUT_DIR / "images" / name), img_crop)
            cv2.imwrite(str(OUT_DIR / "masks" / name), mask_crop)
            total += 1

        print(f"{p.name}: {len(boxes)} crops")

    print("done. total crops:", total)


if __name__ == "__main__":
    main()