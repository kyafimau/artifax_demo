import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2
import traceback
from pathlib import Path

from stitch import config as cfg
from stitch.analyze import Segmentation, StitchAnalysis


IN_DIR = Path(r"C:\Users\k2.efimov\scripts\rfx_leathher\data\final\o1\images\stitch_view\right")
OUT_DIR = Path(r"C:\Users\k2.efimov\scripts\rfx_leathher\data\final\o1\images\stitch_view\right\results")


def main():
    seg = Segmentation()
    sa = StitchAnalysis()

    (OUT_DIR / "overlay").mkdir(parents=True, exist_ok=True)
    variant_dirs = {}
    for idx, tol in enumerate(cfg.tols):
        key = f"deviation_imgs_{idx}"
        variant_dir = OUT_DIR / key
        variant_dir.mkdir(parents=True, exist_ok=True)
        variant_dirs[tol] = variant_dir

    paths = sorted(IN_DIR.rglob("*.png"))
    print("images:", len(paths), flush=True)

    for i, p in enumerate(paths, 1):
        try:
            img = cv2.imread(str(p))
            if img is None:
                print(f"[{i}/{len(paths)}] SKIP (unreadable): {p.name}", flush=True)
                continue

            res = seg.process(img, refine_stitch=True)
            analysis = sa.analyze(
                res["stitch_masks"], roi=seg.roi, tols=cfg.tols
            )
            if analysis is None:
                print(f"[{i}/{len(paths)}] SKIP (no analysis): {p.name}", flush=True)
                continue

            overlay = sa.draw_overlay(img, res["stitch_masks"])
            cv2.imwrite(
                str(OUT_DIR / "overlay" / f"{p.stem}.png"),
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
            )

            for tol in cfg.tols:
                variant = analysis["variants"][tol]
                check = sa.check_deviation(res["stitch_masks"], variant)
                deviation_img = sa.draw_deviation(img, check)

                cv2.imwrite(
                    str(variant_dirs[tol] / f"{p.stem}.png"),
                    cv2.cvtColor(deviation_img, cv2.COLOR_RGB2BGR),
                )

            print(f"[{i}/{len(paths)}] saved {p.stem}", flush=True)
        except Exception as e:
            print(f"[{i}/{len(paths)}] ERROR {p.name}: {e}", flush=True)
            traceback.print_exc()

    print("done", flush=True)


if __name__ == "__main__":
    main()