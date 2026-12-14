import cv2
import numpy as np
import matplotlib.pyplot as plt

from utils import make_crops
from models.rfdetr_onnx import RfdetrONNXSeg
from models.segformer_onnx import SegformerONNX
from stitch import config as cfg


class Segmentation:
    def __init__(self):
        self.crop_size = cfg.crop_size
        self.intersection = cfg.intersection
        self.conf = cfg.conf
        self.device = cfg.device

        self.leather_detail_model = self.prepare_segmentation_model()
        self.stitch_model = self.prepare_stitch_model()

    def prepare_segmentation_model(self): 
        model = SegformerONNX(
            cfg.LEATHER_DETAIL_MODEL_PATH, 
            inps=(cfg.seg_inps, cfg.seg_inps), device=self.device
        )
        return model

    def prepare_stitch_model(self):
        model = RfdetrONNXSeg(
            cfg.STITCH_MODEL_PATH,
            device=self.device,
            conf_threshold=self.conf,
        )
        return model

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

        rx0, ry0, rx1, ry1 = cfg.ROI_RELATIVE
        x0 = int(round(bx0 + rx0 * bw));  x1 = int(round(bx0 + rx1 * bw))
        y0 = int(round(by0 + ry0 * bh));  y1 = int(round(by0 + ry1 * bh))

        x0, x1 = max(0, min(x0, width)), max(0, min(x1, width))
        y0, y1 = max(0, min(y0, height)), max(0, min(y1, height))
        self.roi = (x0 / width, y0 / height, x1 / width, y1 / height) if (x1 > x0 and y1 > y0) else roi_default
        return self.roi

    def refine_stitch(self, img, mask):
        height, width = img.shape[:2]
        n_sides = self.stitch_model.num_classes or 2
        masks = [np.zeros((height, width), dtype=np.uint8) for _ in range(n_sides)]

        rx0, ry0, rx1, ry1 = self.roi
        x0, x1 = int(round(rx0 * width)), int(round(rx1 * width))
        y0, y1 = int(round(ry0 * height)), int(round(ry1 * height))

        img_roi = img[y0:y1, x0:x1]
        mask_roi = mask[y0:y1, x0:x1]
        mask_roi = self._largest_component(mask_roi)

        boxes = make_crops(img_roi, mask_roi, self.crop_size, self.intersection)

        for bx0, by0, bx1, by1 in boxes:
            crop = img_roi[by0:by1, bx0:bx1]
            crop_masks = self.stitch_model.process(crop)          # {class id: mask}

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

        return masks

    @staticmethod
    def _largest_component(mask):
        binary = (np.asarray(mask) > 0).astype(np.uint8)
        if not binary.any():
            return binary
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if n <= 1:
            return binary
        largest = int(np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1)
        return labels == largest

    def process(self, img, refine_stitch=True):
        mask = self.leather_detail_model.process(img)
        mask_obj = mask > 0
        mask_stitch_raw = mask == 2
        stitch_masks = None

        if refine_stitch:
            self.set_roi(mask_obj)
            stitch_masks = self.refine_stitch(img, mask_stitch_raw)

        return {
            "mask": mask_obj,
            "mask_stitch_raw": mask_stitch_raw,
            "stitch_masks": stitch_masks
        }


class StitchAnalysis:
    def __init__(self):
        self.linestep = cfg.linestep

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
    
    def analyze(self, stitch_masks, roi=None):
        if not stitch_masks or len(stitch_masks) < 3:
            return None

        lines = [self.mask_to_line(m) for m in stitch_masks]
        if any(line is None for line in lines):
            return None

        left, center, right = lines[0], lines[1], lines[2]
        result = {
            "left": self.match_lines(left, center),
            "right": self.match_lines(right, center),
        }

        if roi is not None:
            h = np.asarray(stitch_masks[0]).shape[0]
            y0, y1 = roi[1] * h, roi[3] * h
            span = (y1 - y0) if y1 > y0 else 1.0
            for d in result.values():
                d["y"] = (np.asarray(d["y"], dtype=np.float64) - y0) / span

        return result

    def detrend(self, values, degree=None):
        degree = cfg.detrend_degree if degree is None else degree
        v = np.asarray(values, dtype=np.float64)
        if len(v) < degree + 2:
            return v - v.mean(), np.full_like(v, v.mean())

        x = np.arange(len(v), dtype=np.float64)
        c = np.polyfit(x, v, degree)
        base = np.polyval(c, x)
        return v - base, base

    def defect_score(self, analysis):
        rl, _ = self.detrend(np.asarray(analysis["left"]["mean"], dtype=np.float64))
        rr, _ = self.detrend(np.asarray(analysis["right"]["mean"], dtype=np.float64))
        y = np.asarray(analysis["left"]["y"], dtype=np.float64)
        sel = (y >= cfg.deviation_y_lo) & (y <= cfg.deviation_y_hi)
        sl = float(rl[sel].std())
        sr = float(rr[sel].std())
        return {
            "left_std": sl,
            "right_std": sr,
            "asymmetry": sl / (sr + 1e-6),
        }

    def plot(self, analysis, ax=None, title=None):
        if not analysis:
            return None

        fig = None
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))

        pair_colors = {
            "left": cfg.STITCH_COLORS[0],
            "right": cfg.STITCH_COLORS[2],
        }

        for name, data in analysis.items():
            if not data:
                continue
            y = np.asarray(data["y"], dtype=np.float64)
            mean = np.asarray(data["mean"], dtype=np.float64)
            resid, _ = self.detrend(mean)
            sel = (y >= cfg.deviation_y_lo) & (y <= cfg.deviation_y_hi)
            color = np.array(pair_colors[name][::-1]) / 255.0
            ax.plot(y[sel], resid[sel], marker="o", color=color, label=name)

        ax.set_xlim(cfg.deviation_y_lo, cfg.deviation_y_hi)
        ax.set_xlabel("stitch height")
        ax.set_ylabel("residual (px)")
        ax.set_title(title or "stitch distance")
        ax.grid(True)
        ax.legend()

        if fig is None:
            fig = ax.figure

        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig)
        return img

    def draw_overlay(self, img, stitch_masks, alpha=0.5, line_thickness=3, colors=None):
        if colors is None:
            colors = cfg.STITCH_COLORS
        canvas = img.copy()
        if canvas.ndim == 2:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

        line_color = (0, 0, 0)

        for i, mask in enumerate(stitch_masks):
            color = colors[i % len(colors)]
            m = np.asarray(mask) > 0

            canvas[m] = (
                canvas[m].astype(np.float32) * (1 - alpha)
                + np.asarray(color, np.float32) * alpha
            ).astype(np.uint8)

            line = self.mask_to_line(mask)
            if line is not None:
                pts = np.round(line).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [pts], False, line_color, line_thickness, cv2.LINE_AA)

        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


    def check_deviation(self, stitch_masks, analysis):
        window = cfg.deviation_window
        frac = cfg.deviation_frac
        threshold = cfg.deviation_threshold

        deviation = {}
        for idx, side in ((0, "left"), (2, "right")):
            segments = []
            mask = np.asarray(stitch_masks[idx]) > 0
            if mask.any():
                line = self.mask_to_line(mask)
                if line is not None:
                    dist = np.asarray(analysis[side]["mean"], dtype=np.float64)
                    y = np.asarray(analysis[side]["y"], dtype=np.float64)
                    sel = (y >= cfg.deviation_y_lo) & (y <= cfg.deviation_y_hi)
                    resid, _ = self.detrend(dist)
                    above = (np.abs(resid) > threshold) & sel

                    kernel = np.ones(min(window, len(above)), dtype=np.float64)
                    count = np.convolve(above.astype(np.float64), kernel, mode="same")
                    denom = np.convolve(np.ones(len(above)), kernel, mode="same")
                    defect = above & (count / np.maximum(denom, 1.0) >= frac)

                    contours, _ = cv2.findContours(
                        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
                    )
                    for cnt in contours:
                        cnt = cnt.reshape(-1, 2)
                        defect_here = np.interp(
                            cnt[:, 1].astype(np.float64), line[:, 1], defect.astype(np.float64)
                        )
                        for k in range(len(cnt) - 1):
                            ok = not (defect_here[k] > 0.5 or defect_here[k + 1] > 0.5)
                            segments.append((tuple(cnt[k]), tuple(cnt[k + 1]), ok))
            deviation[side] = segments
        return deviation

    def draw_deviation(self, img, deviation, ok_color=(0, 255, 0),
                       bad_color=(0, 0, 255), thickness=4):
        canvas = img.copy()
        if canvas.ndim == 2:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

        for segments in deviation.values():
            for p0, p1, ok in segments:
                color = ok_color if ok else bad_color
                cv2.line(canvas, p0, p1, color, thickness, cv2.LINE_AA)

        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def main(img):
    seg = Segmentation()
    sa = StitchAnalysis()
    res_seg = seg.process(img, refine_stitch=True)
    mask_all = np.zeros_like(res_seg["mask"], dtype=np.float32)
    mask_all[res_seg["mask"]] = 1
    mask_all[res_seg["mask_stitch_raw"]] = 2
    
    for i, sm in enumerate(res_seg["stitch_masks"]):
        mask_all[sm>0] = 3 + i
    
    mask_all = mask_all / mask_all.max()

    analysis = sa.analyze(res_seg["stitch_masks"], roi=seg.roi)
    plot_img = sa.plot(analysis)
    vis = sa.draw_overlay(img, res_seg["stitch_masks"])
    deviation = sa.check_deviation(res_seg["stitch_masks"], analysis)
    res_img = sa.draw_deviation(img, deviation)

    ret = {
        "res_img": res_img,
        "mask_all": mask_all,
        "overlay": vis,
        "plot": plot_img,
    }

    return ret


if __name__ == "__main__":
    im = cv2.imread(
        fr"C:\Users\k2.efimov\scripts\rfx_leathher\data\final\o1\images\stitch_view\right\Image__2026-12-09__15-05-46.png"
    )
    res = main(im)

    plt.figure()
    plt.imshow(res["mask_all"])
    plt.show()

