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

    @staticmethod
    def _clip_line(line, y_lo, y_hi):
        if line is None or len(line) < 2 or y_hi <= y_lo:
            return None
        line = np.asarray(line, dtype=np.float64)
        ys = line[:, 1]
        if ys.min() > y_hi or ys.max() < y_lo:
            return None

        pieces = []
        if ys.min() < y_lo < ys.max():
            pieces.append([[np.interp(y_lo, ys, line[:, 0]), y_lo]])
        interior = line[(ys >= y_lo) & (ys <= y_hi)]
        if len(interior):
            pieces.append(interior)
        if ys.min() < y_hi < ys.max():
            pieces.append([[np.interp(y_hi, ys, line[:, 0]), y_hi]])

        if not pieces:
            return None
        clipped = np.vstack(pieces)
        clipped = clipped[np.argsort(clipped[:, 1])]
        return clipped if len(clipped) >= 2 else None

    @staticmethod
    def _pair_masks(stitch_masks):
        if not stitch_masks:
            return None
        if len(stitch_masks) >= 3:
            return np.asarray(stitch_masks[0]), np.asarray(stitch_masks[2])
        if len(stitch_masks) == 2:
            return np.asarray(stitch_masks[0]), np.asarray(stitch_masks[1])
        return None

    def match_lines(self, src, dst, k=3):
        kk = min(k, len(dst))
        d = np.linalg.norm(src[:, None, :] - dst[None, :, :], axis=2)
        idx = np.argsort(d, axis=1)[:, :kk]
        nearest = np.take_along_axis(d, idx, axis=1)
        mean = nearest.mean(axis=1)
        order = np.argsort(src[:, 1])
        return {"y": src[order, 1], "mean": mean[order]}

    def analyze(self, stitch_masks, roi=None):
        pair = self._pair_masks(stitch_masks)
        if pair is None:
            return None

        left_mask, right_mask = pair
        left_line = self.mask_to_line(left_mask)
        right_line = self.mask_to_line(right_mask)
        if left_line is None or right_line is None:
            return None

        y0 = 0.0
        span = 1.0
        if roi is not None:
            h = left_mask.shape[0]
            y0, y1 = roi[1] * h, roi[3] * h
            span = (y1 - y0) if y1 > y0 else 1.0
            win_lo = y0 + cfg.deviation_y_lo * span
            win_hi = y0 + cfg.deviation_y_hi * span
            left_line = self._clip_line(left_line, win_lo, win_hi)
            right_line = self._clip_line(right_line, win_lo, win_hi)
            if left_line is None or right_line is None:
                return None

        common_lo = max(left_line[:, 1].min(), right_line[:, 1].min())
        common_hi = min(left_line[:, 1].max(), right_line[:, 1].max())
        left_line = self._clip_line(left_line, common_lo, common_hi)
        right_line = self._clip_line(right_line, common_lo, common_hi)
        if left_line is None or right_line is None:
            return None

        n_grid = max(2, int(np.ceil((common_hi - common_lo) / self.linestep)) + 1)
        y_grid = np.linspace(common_lo, common_hi, n_grid)
        left_line = np.column_stack([
            np.interp(y_grid, left_line[:, 1], left_line[:, 0]), y_grid
        ])
        right_line = np.column_stack([
            np.interp(y_grid, right_line[:, 1], right_line[:, 0]), y_grid
        ])

        result = {
            "left": self.match_lines(left_line, right_line),
            "right": self.match_lines(right_line, left_line),
        }
        for data in result.values():
            data["y_px"] = np.asarray(data["y"], dtype=np.float64).copy()

        if roi is not None:
            for data in result.values():
                data["y"] = (np.asarray(data["y"], dtype=np.float64) - y0) / span

        distances = [
            np.asarray(result[side]["mean"], dtype=np.float64)
            for side in ("left", "right")
        ]
        avg_distance = float(np.mean(np.concatenate(distances)))
        if avg_distance <= 1e-6:
            return None

        tol = float(cfg.distance_tolerance_pct) / 100.0
        lo = avg_distance * (1.0 - tol)
        hi = avg_distance * (1.0 + tol)

        result["avg_distance"] = avg_distance
        result["lo"] = lo
        result["hi"] = hi
        result["tolerance_pct"] = float(cfg.distance_tolerance_pct)
        for side in ("left", "right"):
            dist = np.asarray(result[side]["mean"], dtype=np.float64)
            result[side]["ok"] = (dist >= lo) & (dist <= hi)

        corridors = {}
        for side, src, dst in (
            ("left", right_line, left_line),
            ("right", left_line, right_line),
        ):
            sign = np.where(dst[:, 0] >= src[:, 0], 1.0, -1.0)
            lo_pts = np.column_stack([src[:, 0] + sign * lo, src[:, 1]])
            hi_pts = np.column_stack([src[:, 0] + sign * hi, src[:, 1]])
            corridors[side] = (lo_pts, hi_pts)
        result["corridors"] = corridors

        return result

    # def plot(self, analysis, ax=None, title=None):
    #     if not analysis:
    #         return None

    #     fig = None
    #     if ax is None:
    #         fig, ax = plt.subplots(figsize=(8, 5))

    #     pair_colors = {
    #         "left": cfg.STITCH_COLORS[0],
    #         "right": cfg.STITCH_COLORS[2],
    #     }
    #     avg = float(analysis["avg_distance"])
    #     lo = float(analysis["lo"])
    #     hi = float(analysis["hi"])
    #     tol_pct = float(analysis.get("tolerance_pct", cfg.distance_tolerance_pct))

    #     for name in ("left", "right"):
    #         data = analysis.get(name)
    #         if not data:
    #             continue
    #         y = np.asarray(data["y"], dtype=np.float64)
    #         mean = np.asarray(data["mean"], dtype=np.float64)
    #         ok = np.asarray(data["ok"], dtype=bool)
    #         sel = (y >= cfg.deviation_y_lo) & (y <= cfg.deviation_y_hi)
    #         color = np.array(pair_colors[name][::-1]) / 255.0
    #         ax.plot(
    #             y[sel], mean[sel], color=color, linewidth=1.5,
    #             marker="o", markersize=3, label=name, zorder=1,
    #         )
    #         ax.scatter(y[sel][ok[sel]], mean[sel][ok[sel]],
    #                    color="#2ca02c", s=26, zorder=3)
    #         ax.scatter(y[sel][~ok[sel]], mean[sel][~ok[sel]],
    #                    color="#d62728", s=26, zorder=4)

    #     ax.axhline(avg, color="0.45", linestyle="--", linewidth=1.1, label="avg distance")
    #     ax.scatter([], [], color="#2ca02c", s=26, label="in range")
    #     ax.scatter([], [], color="#d62728", s=26, label="out of range")

    #     ax.set_xlim(cfg.deviation_y_lo, cfg.deviation_y_hi)
    #     ax.set_xlabel("stitch height")
    #     ax.set_ylabel("distance (px)")
    #     ax.set_title(
    #         title
    #         or f"avg distance = {avg:.1f} px | range {lo:.1f}-{hi:.1f} px (+/-{tol_pct:.0f}%)"
    #     )
    #     ax.grid(True)
    #     ax.legend()

    #     if fig is None:
    #         fig = ax.figure

    #     fig.canvas.draw()
    #     img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    #     plt.close(fig)
    #     return img

    def draw_overlay(self, img, stitch_masks, alpha=0.5, line_thickness=3, colors=None):
        pair = self._pair_masks(stitch_masks)
        if pair is None:
            pair = ()
        if colors is None:
            colors = [cfg.STITCH_COLORS[0], cfg.STITCH_COLORS[2]]
        canvas = img.copy()
        if canvas.ndim == 2:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

        line_color = (0, 0, 0)

        for i, mask in enumerate(pair):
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
        deviation = {"left": [], "right": [], "corridors": {}}
        pair = self._pair_masks(stitch_masks)
        if pair is None or not analysis:
            return deviation
        deviation["corridors"] = analysis.get("corridors", {})

        for mask, side in zip(pair, ("left", "right")):
            segments = []
            data = analysis.get(side)
            mask = np.asarray(mask) > 0
            if mask.any() and data is not None:
                line_y = data.get("y_px")
                if line_y is not None:
                    line_y = np.asarray(line_y, dtype=np.float64)
                    ok = np.asarray(data["ok"], dtype=np.float64)

                    contours, _ = cv2.findContours(
                        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
                    )
                    y_lo, y_hi = line_y.min(), line_y.max()
                    for cnt in contours:
                        cnt = cnt.reshape(-1, 2)
                        ok_here = np.interp(
                            cnt[:, 1].astype(np.float64), line_y, ok
                        ) > 0.5
                        in_range = (
                            (cnt[:, 1] >= y_lo) & (cnt[:, 1] <= y_hi)
                        )
                        for k in range(len(cnt) - 1):
                            if not (in_range[k] and in_range[k + 1]):
                                continue
                            ok_seg = bool(ok_here[k] and ok_here[k + 1])
                            segments.append((tuple(cnt[k]), tuple(cnt[k + 1]), ok_seg))
            deviation[side] = segments
        return deviation

    def draw_deviation(self, img, deviation, ok_color=(0, 255, 0),
                       bad_color=(0, 0, 255), thickness=4,
                       corridor_color=(0, 255, 255), corridor_thickness=2):
        canvas = img.copy()
        if canvas.ndim == 2:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

        for side in ("left", "right"):
            for p0, p1, ok in deviation.get(side, []):
                color = ok_color if ok else bad_color
                cv2.line(canvas, p0, p1, color, thickness, cv2.LINE_AA)

        corridors = deviation.get("corridors", {})
        for lo_pts, hi_pts in corridors.values():
            for curve in (lo_pts, hi_pts):
                if len(curve) >= 2:
                    pts = np.round(curve).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(
                        canvas, [pts], False, corridor_color,
                        corridor_thickness, cv2.LINE_AA,
                    )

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
    # plot_img = sa.plot(analysis)
    vis = sa.draw_overlay(img, res_seg["stitch_masks"])
    deviation = sa.check_deviation(res_seg["stitch_masks"], analysis)
    res_img = sa.draw_deviation(img, deviation)

    ret = {
        "res_img": res_img,
        "mask_all": mask_all,
        "overlay": vis,
        "plot": vis,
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