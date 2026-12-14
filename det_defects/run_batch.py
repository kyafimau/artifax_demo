import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2
from pathlib import Path
import traceback

from det_defects.analyze import DefectsPipeline, Analyze


IN_DIR = Path(r"C:\Users\k2.efimov\scripts\rfx_leathher\data\final\o1\data_defects\test")
OUT_DIR = Path(r"C:\Users\k2.efimov\scripts\artifax_demo\results\front_side_view")


def main():
    pipeline = DefectsPipeline()
    vis = Analyze()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    paths = sorted(IN_DIR.glob("*.png"))
    print(f"total images: {len(paths)}")

    for i, p in enumerate(paths, 1):
        try:
            img = cv2.imread(str(p))
            if img is None:
                print(f"[{i}/{len(paths)}] SKIP (cannot read): {p.name}")
                continue

            dets, amap = pipeline.process(img)
            detection_image = vis.draw_dets(img.copy(), dets)
            combined = vis.draw_anomaly_contours(detection_image.copy(), amap)

            out_path = OUT_DIR / (p.stem + "_combined.png")
            cv2.imwrite(str(out_path), combined)
            print(f"[{i}/{len(paths)}] saved: {out_path.name}", flush=True)
        except Exception as e:
            print(f"[{i}/{len(paths)}] ERROR on {p.name}: {e}", flush=True)
            traceback.print_exc()

    print("done")


if __name__ == "__main__":
    main()