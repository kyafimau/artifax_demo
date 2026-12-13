import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2
import numpy as np
import matplotlib.pyplot as plt

from stitch.utils import make_crops
from models.rfdetr_onnx import RfdetrONNXSeg
from models.segformer_onnx import SegformerONNX


STITCH_MODEL_PATH = os.path.join(ROOT, "models", "stitching_rfdetrm216_seg.onnx")
LEATHER_DETAIL_MODEL_PATH = os.path.join(ROOT, "models", "leather_detail_segmentation", "model.onnx")
ROI_RELATIVE = (0, 0.2, 1, 0.9)
STITCH_1_COLOR = (200,0,0)
STITCH_2_COLOR = (0,0,200)
STITCH_COLORS = [STITCH_1_COLOR, STITCH_2_COLOR]

class Segmentor:
    def __init__(self, device=None, conf=0.5):
        self.crop_size = 224
        self.intersection = 0.25
        self.linestep = 10
        self.conf = conf
        self.device = device
        self.leather_detail_model = self.prepare_segmentation_model()
        self.stitch_model = self.prepare_stitch_model()

    def prepare_segmentation_model(self): 
        model = SegformerONNX(
            LEATHER_DETAIL_MODEL_PATH, 
            inps=(512,512),
            device=self.device or "cpu"
        )
        return model

    def prepare_stitch_model(self):
        model = RfdetrONNXSeg(
            STITCH_MODEL_PATH,
            device=self.device or "cpu",
            conf_threshold=self.conf,
        )
        return model

    def mask_to_line(self, mask):
        mask = np.asarray(mask)
        if mask.ndim == 3:
            mask = mask[..., 0]

        ys, xs = np.nonzero(mask > 0)
        if ys.size < 2:
            return None

        vertical = (ys.max() - ys.min()) >= (xs.max() - xs.min())
        primary = ys if vertical else xs

        line = []
        for a in range(int(primary.min()), int(primary.max()) + 1, self.linestep):
            sel = (primary >= a) & (primary < a + self.linestep)
            if sel.any():
                line.append((xs[sel].mean(), ys[sel].mean()))

        return np.asarray(line, dtype=np.float64) if len(line) >= 2 else None

    def match_lines(self, src, dst, k=3):
        kk = min(k, len(dst))
        d = np.linalg.norm(src[:, None, :] - dst[None, :, :], axis=2)
        idx = np.argsort(d, axis=1)[:, :kk]
        nearest = np.take_along_axis(d, idx, axis=1)
        mean = nearest.mean(axis=1)
        order = np.argsort(src[:, 1])
        return {"y": src[order, 1], "mean": mean[order]}
    
    def analyze_lines(self, line_a, line_b):
        line_a = np.asarray(line_a, dtype=np.float64)
        line_b = np.asarray(line_b, dtype=np.float64)
        if line_a.ndim != 2 or line_b.ndim != 2 or len(line_a) == 0 or len(line_b) == 0:
            return None
        
        return {"a": self.match_lines(line_a, line_b), "b": self.match_lines(line_b, line_a)}

    def plot_lines_analysis(self, analysis, ax=None, title=None, save_path=None):
        if not analysis:
            return None

        fig = None
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))

        for i, key in enumerate(("a", "b")):
            data = analysis.get(key)
            if not data:
                continue
            ax.plot(
                data["y"],
                data["mean"],
                marker="o",
                color=np.array(STITCH_COLORS[i][::-1])/255,
                label=f"line {key}",
            )

        ax.set_xlabel("y")
        ax.set_ylabel("mean distance")
        ax.set_title(title or "line analysis")
        ax.grid(True)
        ax.legend()

        if fig is None:
            fig = ax.figure
        if save_path is not None:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def draw_stitch_mask(self, img, mask, color=(0,0,200)):
        canvas = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
        canvas[mask > 0] = (canvas[mask > 0] * 0.55 + np.array(color) * 0.45).astype(np.uint8)
        return canvas
    
    def draw_stitch_line(self, img, lines, color=None, thickness=1):
        canvas = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
        palette = [(0, 0, 255), (0, 255, 0), (255, 160, 0), (0, 220, 220)]
        for i, line in enumerate(lines):
            line_color = color if color is not None else palette[i % len(palette)]
            pts = np.round(line).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], False, line_color, thickness, cv2.LINE_AA)
            for x, y in pts.reshape(-1, 2):
                cv2.circle(canvas, (int(x), int(y)), thickness, line_color, -1)
        return canvas

    def set_roi(self, mask):
        roi_default = (0, 0, 1, 1)
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            self.roi = roi_default
            return roi_default

        bx0, bx1 = int(xs.min()), int(xs.max()) + 1
        by0, by1 = int(ys.min()), int(ys.max()) + 1
        bw, bh = bx1 - bx0, by1 - by0
        height, width = mask.shape[:2]

        rx0, ry0, rx1, ry1 = ROI_RELATIVE
        x0 = int(round(bx0 + rx0 * bw));  x1 = int(round(bx0 + rx1 * bw))
        y0 = int(round(by0 + ry0 * bh));  y1 = int(round(by0 + ry1 * bh))

        x0, x1 = max(0, min(x0, width)), max(0, min(x1, width))
        y0, y1 = max(0, min(y0, height)), max(0, min(y1, height))
        self.roi = (x0 / width, y0 / height, x1 / width, y1 / height) if (x1 > x0 and y1 > y0) else roi_default
        return self.roi

    def draw_roi(self, img, color=(0, 200, 0), thickness=5):
        canvas = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()

        roi = getattr(self, "roi", None)
        if roi is None:
            return canvas

        height, width = canvas.shape[:2]
        rx0, ry0, rx1, ry1 = roi
        x0, x1 = int(round(rx0 * width)), int(round(rx1 * width))
        y0, y1 = int(round(ry0 * height)), int(round(ry1 * height))

        cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), color, thickness)
        return canvas

    def refine_stitch(self, img, mask):
        height, width = img.shape[:2]
        n_sides = self.stitch_model.num_classes or 2
        masks = [np.zeros((height, width), dtype=np.uint8) for _ in range(n_sides)]

        rx0, ry0, rx1, ry1 = self.roi
        x0, x1 = int(round(rx0 * width)), int(round(rx1 * width))
        y0, y1 = int(round(ry0 * height)), int(round(ry1 * height))

        img_roi = img[y0:y1, x0:x1]
        mask_roi = mask[y0:y1, x0:x1]

        boxes = make_crops(img_roi, mask_roi, self.crop_size, self.intersection)

        for bx0, by0, bx1, by1 in boxes:
            crop = img_roi[by0:by1, bx0:bx1]
            crop_masks = self.stitch_model.process(crop)          # {номер класса: маска}

            for side, instance in crop_masks.items():
                if instance is None or not instance.any():
                    continue
                if instance.shape != (by1 - by0, bx1 - bx0):
                    instance = cv2.resize(
                        instance.astype(np.uint8),
                        (bx1 - bx0, by1 - by0),
                        interpolation=cv2.INTER_NEAREST,
                    ) > 0
                masks[side][y0 + by0 : y0 + by1, x0 + bx0 : x0 + bx1] |= (
                    instance.astype(np.uint8)
                )

        return [m * 255 for m in masks]

    def process(self, img, refine_stitch=True):
        mask = self.leather_detail_model.process(img)
        mask_obj = mask > 0
        mask_stitch_raw = mask == 2
        stitch_masks = None
        stitch_lines = None
        stitch_analysis = None

        if refine_stitch:
            self.set_roi(mask_obj)
            stitch_masks = self.refine_stitch(img, mask_stitch_raw)
            stitch_lines = [
                line
                for line in (self.mask_to_line(m) for m in stitch_masks)
                if line is not None
            ]
            if len(stitch_lines) >= 2:
                stitch_analysis = self.analyze_lines(stitch_lines[0], stitch_lines[1])

        return {
            "mask": mask_obj,
            "stitch_masks": stitch_masks,
            "stitch_lines": stitch_lines,
            "stitch_analysis": stitch_analysis,
        }


if __name__ == "__main__":
    im = cv2.imread(
        fr"C:\Users\k2.efimov\scripts\rfx_leathher\data\final\o1\images\stitch_view\Image__2026-12-09__15-07-32.png"
    )
    segmentor = Segmentor(device="cpu")
    results = segmentor.process(im)

    vis = im.copy()
    mask = results["mask"]

    # for i, stitch_mask in enumerate(results["stitch_masks"]):
    #     vis = segmentor.draw_stitch_mask(vis, stitch_mask, color=STITCH_COLORS[i])
    # vis = segmentor.draw_stitch_line(vis, results["stitch_lines"], color=(0,0,0), thickness=2)
    # vis = segmentor.draw_roi(vis, color=(170,170,170))
    # stitch_analysis_graph = segmentor.plot_lines_analysis(results["stitch_analysis"])

    # cv2.imwrite(os.path.join(out_dir, "mask_merged_overlay.png"), vis)
    plt.figure()
    plt.imshow(mask)
    plt.show()

