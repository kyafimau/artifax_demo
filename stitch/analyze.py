import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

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
    def _arc_resample(pts, n):
        pts = np.asarray(pts, dtype=np.float64)
        ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(ds)])
        total = float(s[-1])
        if total < 1e-6:
            return pts.copy()
        s_new = np.linspace(0.0, total, n)
        x_new = np.interp(s_new, s, pts[:, 0])
        y_new = np.interp(s_new, s, pts[:, 1])
        return np.column_stack([x_new, y_new])

    @staticmethod
    def _perp_dist_polyline(pts, target):
        pts = np.asarray(pts, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        a = target[:-1]
        b = target[1:]
        ab = b - a
        ab2 = np.sum(ab * ab, axis=1) + 1e-12
        ap = pts[:, None, :] - a[None, :, :]
        t = np.clip(
            np.sum(ap * ab[None, :, :], axis=2) / ab2[None, :], 0.0, 1.0
        )
        proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        d = np.linalg.norm(pts[:, None, :] - proj, axis=2)
        idx = np.argmin(d, axis=1)
        ar = np.arange(len(pts))
        return d[ar, idx], proj[ar, idx]

    def _normal_dist_polyline(self, pts, target_line, window=2):
        pts = np.asarray(pts, dtype=np.float64)
        target_line = np.asarray(target_line, dtype=np.float64)
        n_target = len(target_line)

        tangents = np.zeros_like(target_line)
        for i in range(n_target):
            lo = max(0, i - window)
            hi = min(n_target - 1, i + window)
            vec = target_line[hi] - target_line[lo]
            norm = float(np.linalg.norm(vec))
            if norm > 1e-9:
                tangents[i] = vec / norm

        distances = []
        near_points = []
        for point in pts:
            # Normal at landing Q: (point - Q) is perpendicular to target tangent
            # at Q. Find where dot(point - Q, tangent(Q)) crosses zero.
            f = np.sum((point - target_line) * tangents, axis=1)
            candidates = []
            for i in range(n_target - 1):
                f0, f1 = f[i], f[i + 1]
                if abs(f0) < 1e-9:
                    candidates.append(target_line[i])
                if f0 * f1 < 0.0:
                    u = f0 / (f0 - f1)
                    candidates.append(
                        target_line[i] + u * (target_line[i + 1] - target_line[i])
                    )
            if abs(f[-1]) < 1e-9:
                candidates.append(target_line[-1])

            if candidates:
                cand = np.asarray(candidates, dtype=np.float64)
                d_cand = np.linalg.norm(cand - point, axis=1)
                best = int(np.argmin(d_cand))
                distances.append(float(d_cand[best]))
                near_points.append(cand[best])
            else:
                min_d, p_near = self._perp_dist_polyline(
                    point[None, :], target_line
                )
                distances.append(float(min_d[0]))
                near_points.append(p_near[0])

        return (
            np.asarray(distances, dtype=np.float64),
            np.asarray(near_points, dtype=np.float64),
        )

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

    def analyze(self, stitch_masks, roi=None):
        pair = self._pair_masks(stitch_masks)
        if pair is None:
            return None

        left_mask, right_mask = pair
        left_line = self.mask_to_line(left_mask)
        right_line = self.mask_to_line(right_mask)
        if left_line is None or right_line is None:
            return None

        full_y_start = float(left_line[:, 1].min())
        full_y_end = float(left_line[:, 1].max())

        if roi is not None:
            h = left_mask.shape[0]
            y0, y1 = roi[1] * h, roi[3] * h
            span = (y1 - y0) if y1 > y0 else 1.0
            win_lo = y0 + cfg.deviation_y_lo * span
            win_hi = y0 + cfg.deviation_y_hi * span
            left_line = self._clip_line(left_line, win_lo, win_hi)
            if left_line is None:
                return None

        left_lo, left_hi = left_line[:, 1].min(), left_line[:, 1].max()
        n_left = max(2, int(np.ceil((left_hi - left_lo) / self.linestep)) + 1)
        y_left = np.linspace(left_lo, left_hi, n_left)
        left_line = np.column_stack([
            np.interp(y_left, left_line[:, 1], left_line[:, 0]), y_left
        ])

        right_lo, right_hi = right_line[:, 1].min(), right_line[:, 1].max()
        n_right = max(2, int(np.ceil((right_hi - right_lo) / self.linestep)) + 1)
        y_right = np.linspace(right_lo, right_hi, n_right)
        right_line = np.column_stack([
            np.interp(y_right, right_line[:, 1], right_line[:, 0]), y_right
        ])

        n_points = int(cfg.distance_points)
        left_pts = self._arc_resample(left_line, n_points)

        left_dist, left_near = self._normal_dist_polyline(
            left_pts, right_line
        )
        measurements = [
            {
                "p0": left_pts[i].copy(),
                "p1": left_near[i].copy(),
                "distance": float(left_dist[i]),
            }
            for i in range(len(left_pts))
        ]

        return {
            "measurements": measurements,
            "full_y_start": full_y_start,
            "full_y_end": full_y_end,
        }

    def plot(self, analysis, ax=None, title=None):
        if not analysis or not analysis.get("measurements"):
            return None

        measurements = analysis["measurements"]
        y = np.asarray(
            [item["p0"][1] for item in measurements], dtype=np.float64
        )
        dist = np.asarray(
            [item["distance"] for item in measurements], dtype=np.float64
        )
        full_y_start = float(analysis.get("full_y_start", y.min()))
        full_y_end = float(analysis.get("full_y_end", y.max()))
        if full_y_end > full_y_start:
            y_rel = (y - full_y_start) / (full_y_end - full_y_start)
        else:
            y_rel = np.zeros_like(y)

        fig = None
        if ax is None:
            fig = Figure(figsize=(8, 5), dpi=100)
            FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)

        ax.plot(
            y_rel, dist, marker="o", markersize=7,
            linewidth=1.8, color="#0600b4",
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("relative y")
        ax.set_title(
            title or f"distance (px)"
        )
        ax.grid(True, alpha=0.4)

        if fig is None:
            fig = ax.figure
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        if ax is fig.axes[0] and fig.canvas is not None and fig is not ax.figure:
            plt.close(fig)
        return img

    @staticmethod
    def mask_map_to_image(mask_ids):
        mask_ids = np.asarray(mask_ids)
        if mask_ids.ndim == 3:
            mask_ids = mask_ids[..., 0]
        height, width = mask_ids.shape
        image = np.zeros((height, width, 3), dtype=np.uint8)
        if mask_ids.size == 0:
            return image

        max_id = max(int(mask_ids.max()), 1)
        cmap = plt.get_cmap("viridis")
        for class_id in range(max_id + 1):
            rgba = cmap(float(class_id) / max_id)
            color = tuple(int(round(float(c) * 255.0)) for c in rgba[:3])
            image[mask_ids == class_id] = color
        return image

    def check_deviation(self, stitch_masks, analysis):
        deviation = {"left": [], "right": [], "measurements": []}
        pair = self._pair_masks(stitch_masks)
        if pair is None or not analysis:
            return deviation
        deviation["measurements"] = analysis.get("measurements", [])

        for mask, side in zip(pair, ("left", "right")):
            mask = np.asarray(mask)
            if mask.ndim == 3:
                mask = mask[..., 0]
            mask = (mask > 0).astype(np.uint8)
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            deviation[side] = [
                cnt.reshape(-1, 2) for cnt in contours if len(cnt) >= 2
            ]
        return deviation

    def draw_deviation(self, img, deviation, contour_color=(0, 255, 0),
                       contour_thickness=3, measurement_color=(0, 0, 0),
                       line_color=(0, 0, 0), text_color=(0, 0, 0),
                       text_outline_color=(255, 255, 255),
                       text_outline_radius=2,
                       line_thickness=1, point_radius=5,
                       text_scale=0.6, text_thickness=1):
        canvas = img.copy()
        if canvas.ndim == 2:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

        for side in ("left", "right"):
            for cnt in deviation.get(side, []):
                pts = np.asarray(cnt, dtype=np.int32).reshape(-1, 1, 2)
                if len(pts) >= 2:
                    cv2.polylines(
                        canvas, [pts], True, contour_color,
                        contour_thickness, cv2.LINE_AA,
                    )

        for item in deviation.get("measurements", []):
            p0 = np.round(np.asarray(item["p0"])).astype(int)
            p1 = np.round(np.asarray(item["p1"])).astype(int)
            point0 = (int(p0[0]), int(p0[1]))
            point1 = (int(p1[0]), int(p1[1]))
            cv2.line(
                canvas, point0, point1, line_color,
                line_thickness, cv2.LINE_AA,
            )
            cv2.circle(
                canvas, point0, point_radius, measurement_color, -1, cv2.LINE_AA
            )
            cv2.circle(
                canvas, point1, point_radius, measurement_color, -1, cv2.LINE_AA
            )

            label = f"{float(item['distance']):.1f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), baseline = cv2.getTextSize(
                label, font, text_scale, text_thickness
            )
            pad = max(2, text_outline_radius + 1)
            mask_w = tw + 2 * pad
            mask_h = th + baseline + 2 * pad
            text_mask = np.zeros((mask_h, mask_w), dtype=np.uint8)
            cv2.putText(
                text_mask, label, (pad, pad + th), font,
                text_scale, 255, text_thickness, cv2.LINE_AA,
            )
            kernel_size = 2 * text_outline_radius + 1
            kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
            outline_mask = cv2.dilate(text_mask, kernel, iterations=1)

            mid_x = (point0[0] + point1[0]) / 2.0
            mid_y = (point0[1] + point1[1]) / 2.0
            x0 = int(round(mid_x - mask_w / 2.0))
            y0 = int(round(mid_y - (pad + th / 2.0)))
            x1 = x0 + mask_w
            y1 = y0 + mask_h
            sx0 = max(0, -x0)
            sy0 = max(0, -y0)
            sx1 = min(mask_w, canvas.shape[1] - x0)
            sy1 = min(mask_h, canvas.shape[0] - y0)
            if sx1 > sx0 and sy1 > sy0:
                region = canvas[y0 + sy0 : y0 + sy1, x0 + sx0 : x0 + sx1]
                outline_here = outline_mask[sy0:sy1, sx0:sx1] > 0
                text_here = text_mask[sy0:sy1, sx0:sx1] > 0
                region[outline_here] = text_outline_color
                region[text_here] = text_color

        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def main(img):
    seg = Segmentation()
    sa = StitchAnalysis()
    res_seg = seg.process(img, refine_stitch=True)
    mask_ids = np.zeros(res_seg["mask"].shape, dtype=np.uint8)
    mask_ids[res_seg["mask"]] = 1
    mask_ids[res_seg["mask_stitch_raw"]] = 2

    for i, sm in enumerate(res_seg["stitch_masks"]):
        mask_ids[sm > 0] = 3 + i

    mask_all = sa.mask_map_to_image(mask_ids)

    analysis = sa.analyze(res_seg["stitch_masks"], roi=seg.roi)
    res_img = None
    plot_img = None
    if analysis is not None:
        deviation = sa.check_deviation(res_seg["stitch_masks"], analysis)
        res_img = sa.draw_deviation(img, deviation)
        plot_img = sa.plot(analysis)

    ret = {
        "res_img": res_img,
        "plot": plot_img,
        "mask_all": mask_all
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