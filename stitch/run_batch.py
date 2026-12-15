import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2
import numpy as np
import traceback
from pathlib import Path

from stitch.analyze import Segmentation, StitchAnalysis


IN_DIR = Path(r"C:\Users\k2.efimov\scripts\rfx_leathher\data\final\o1\images\stitch_view\right")
OUT_DIR = Path(r"C:\Users\k2.efimov\scripts\rfx_leathher\data\final\o1\images\stitch_view\right\results")


def main():
    seg = Segmentation()
    sa = StitchAnalysis()

    (OUT_DIR / "deviation").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "plot").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "mask_all").mkdir(parents=True, exist_ok=True)

    paths = sorted(IN_DIR.rglob("*.png"))
    print("images:", len(paths), flush=True)

    for i, p in enumerate(paths, 1):
        try:
            img = cv2.imread(str(p))
            if img is None:
                print(f"[{i}/{len(paths)}] SKIP (unreadable): {p.name}", flush=True)
                continue

            res = seg.process(img, refine_stitch=True)
            analysis = sa.analyze(res["stitch_masks"], roi=seg.roi)
            if analysis is None:
                print(f"[{i}/{len(paths)}] SKIP (no analysis): {p.name}", flush=True)
                continue

            mask_ids = np.zeros(res["mask"].shape, dtype=np.uint8)
            mask_ids[res["mask"]] = 1
            mask_ids[res["mask_stitch_raw"]] = 2
            for idx, sm in enumerate(res["stitch_masks"]):
                mask_ids[sm > 0] = 3 + idx
            mask_all = sa.mask_map_to_image(mask_ids)
            cv2.imwrite(
                str(OUT_DIR / "mask_all" / f"{p.stem}.png"),
                cv2.cvtColor(mask_all, cv2.COLOR_RGB2BGR),
            )

            check = sa.check_deviation(res["stitch_masks"], analysis)
            deviation_img = sa.draw_deviation(img, check)
            cv2.imwrite(
                str(OUT_DIR / "deviation" / f"{p.stem}.png"),
                cv2.cvtColor(deviation_img, cv2.COLOR_RGB2BGR),
            )

            plot_img = sa.plot(analysis)
            if plot_img is not None:
                cv2.imwrite(
                    str(OUT_DIR / "plot" / f"{p.stem}.png"),
                    cv2.cvtColor(plot_img, cv2.COLOR_RGB2BGR),
                )

            print(f"[{i}/{len(paths)}] saved {p.stem}", flush=True)
        except Exception as e:
            print(f"[{i}/{len(paths)}] ERROR {p.name}: {e}", flush=True)
            traceback.print_exc()

    print("done", flush=True)


if __name__ == "__main__":
    main()