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

    @staticmethod
    def _gaussian_smooth_1d(values, sigma):
        v = np.asarray(values, dtype=np.float64)
        if sigma <= 0 or len(v) < 3:
            return v.copy()
        radius = max(1, int(round(4.0 * sigma)))
        radius = min(radius, len(v) - 1)
        x = np.arange(-radius, radius + 1, dtype=np.float64)
        kernel = np.exp(-0.5 * (x / sigma) ** 2)
        kernel /= kernel.sum()
        padded = np.pad(v, radius, mode="reflect")
        return np.convolve(padded, kernel, mode="valid")

    @staticmethod
    def _arc_resample(pts, n):
        pts = np.asarray(pts, dtype=np.float64)
        ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(ds)])
        total = float(s[-1])
        if total < 1e-6:
            return pts.copy(), np.linspace(0.0, 1.0, len(pts))
        s_new = np.linspace(0.0, total, n)
        x_new = np.interp(s_new, s, pts[:, 0])
        y_new = np.interp(s_new, s, pts[:, 1])
        return np.column_stack([x_new, y_new]), s_new / total

    @staticmethod
    def _perp_dist_polyline(pts, target):
        a = target[:-1]
        b = target[1:]
        ab = b - a
        ab2 = np.sum(ab * ab, axis=1) + 1e-12
        ap = pts[:, None, :] - a[None, :, :]
        t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab2[None, :], 0.0, 1.0)
        proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        d = np.linalg.norm(pts[:, None, :] - proj, axis=2)
        idx = np.argmin(d, axis=1)
        ar = np.arange(len(pts))
        min_d = d[ar, idx]
        p_near = proj[ar, idx]
        t_best = t[ar, idx]
        hit_end = ((idx == 0) & (t_best <= 1e-6)) | (
            (idx == len(a) - 1) & (t_best >= 1.0 - 1e-6)
        )
        return min_d, p_near, hit_end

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

    def detrend(self, values, x=None, degree=None, robust=True):
        degree = cfg.detrend_degree if degree is None else degree
        v = np.asarray(values, dtype=np.float64)
        if len(v) < degree + 2:
            base = np.full_like(v, v.mean() if len(v) else 0.0)
            return v - base, base

        if x is None:
            x = np.linspace(0.0, 1.0, len(v), dtype=np.float64)
        else:
            x = np.asarray(x, dtype=np.float64)

        if not robust:
            c = np.polyfit(x, v, degree)
            base = np.polyval(c, x)
            return v - base, base

        w = np.ones_like(v, dtype=np.float64)
        delta = cfg.huber_delta
        for _ in range(cfg.huber_iters):
            c = np.polyfit(x, v, degree, w=np.sqrt(w))
            r = v - np.polyval(c, x)
            abs_r = np.abs(r)
            mad = float(np.median(abs_r)) * 1.4826 + 1e-6
            thr = delta * mad
            w = np.where(abs_r <= thr, 1.0, thr / (abs_r + 1e-12))

        base = np.polyval(c, x)
        return v - base, base

    def analyze(self, stitch_masks, roi=None):
        if not stitch_masks or len(stitch_masks) < 3:
            return None

        lines = [self.mask_to_line(m) for m in stitch_masks]
        if any(line is None for line in lines):
            return None

        n_pts = cfg.arc_points
        left_r, _ = self._arc_resample(lines[0], n_pts)
        center_r, s_c = self._arc_resample(lines[1], n_pts)
        right_r, _ = self._arc_resample(lines[2], n_pts)

        d_l, p_l, end_l = self._perp_dist_polyline(center_r, left_r)
        d_r, p_r, end_r = self._perp_dist_polyline(center_r, right_r)

        valid = (
            (~end_l)
            & (~end_r)
            & (s_c >= cfg.valid_s_lo)
            & (s_c <= cfg.valid_s_hi)
        )
        if valid.sum() < cfg.detrend_degree + 4:
            return None

        s = s_c[valid]
        dl_raw = d_l[valid]
        dr_raw = d_r[valid]
        dl_sm = self._gaussian_smooth_1d(dl_raw, cfg.smooth_sigma)
        dr_sm = self._gaussian_smooth_1d(dr_raw, cfg.smooth_sigma)
        w_sm = dl_sm + dr_sm
        w_med = float(np.median(w_sm))
        if w_med <= 1e-6:
            return None

        rl, bl = self.detrend(dl_sm, x=s)
        rr, br = self.detrend(dr_sm, x=s)
        tol = float(cfg.deviation_tolerance_pct) / 100.0

        c_pts = center_r[valid]
        pl_pts = p_l[valid]
        pr_pts = p_r[valid]

        def build_side(d_sm, d_raw, resid, base, pts):
            lo = base * (1.0 - tol)
            hi = base * (1.0 + tol)
            dev_pct = (d_sm - base) / np.maximum(base, 1e-6) * 100.0
            vec = pts - c_pts
            norm = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12
            unit = vec / norm
            corridor_lo = c_pts + lo[:, None] * unit
            corridor_hi = c_pts + hi[:, None] * unit
            return {
                "s": s,
                "y": s,
                "mean": d_sm,
                "raw": d_raw,
                "resid": resid,
                "base": base,
                "lo": lo,
                "hi": hi,
                "dev_pct": dev_pct,
                "pts": pts,
                "corridor_lo": corridor_lo,
                "corridor_hi": corridor_hi,
            }

        result = {
            "s": s,
            "tolerance_pct": float(cfg.deviation_tolerance_pct),
            "width_median": w_med,
            "width": w_sm,
            "center_pts": c_pts,
            "left": build_side(dl_sm, dl_raw, rl, bl, pl_pts),
            "right": build_side(dr_sm, dr_raw, rr, br, pr_pts),
        }

        if roi is not None:
            h = np.asarray(stitch_masks[0]).shape[0]
            y0, y1 = roi[1] * h, roi[3] * h
            span = (y1 - y0) if y1 > y0 else 1.0
            for side in ("left", "right"):
                result[side]["y"] = (result[side]["pts"][:, 1] - y0) / span

        return result

    def _side_defect_mask(self, analysis, side, tolerance_pct=None):
        s = np.asarray(analysis["s"], dtype=np.float64)
        loc = (s >= cfg.localize_s_lo) & (s <= cfg.localize_s_hi)
        d = np.asarray(analysis[side]["mean"], dtype=np.float64)
        base = np.asarray(analysis[side]["base"], dtype=np.float64)
        tol = (
            float(cfg.deviation_tolerance_pct if tolerance_pct is None else tolerance_pct)
            / 100.0
        )
        lo = base * (1.0 - tol)
        hi = base * (1.0 + tol)
        return ((d < lo) | (d > hi)) & loc

    def defect_score(self, analysis, tolerance_pct=None):
        if not analysis:
            return None

        tol_pct = float(
            cfg.deviation_tolerance_pct if tolerance_pct is None else tolerance_pct
        )
        s = np.asarray(analysis["s"], dtype=np.float64)
        loc = (s >= cfg.localize_s_lo) & (s <= cfg.localize_s_hi)

        def side_max_dev(side):
            dev = np.abs(np.asarray(analysis[side]["dev_pct"], dtype=np.float64))
            return float(dev[loc].max()) if loc.any() else float(dev.max())

        left_mask = self._side_defect_mask(analysis, "left", tol_pct)
        right_mask = self._side_defect_mask(analysis, "right", tol_pct)
        left_defect = bool(left_mask.any())
        right_defect = bool(right_mask.any())

        defect_sides = []
        if left_defect:
            defect_sides.append("left")
        if right_defect:
            defect_sides.append("right")

        return {
            "tolerance_pct": tol_pct,
            "left_max_dev_pct": side_max_dev("left"),
            "right_max_dev_pct": side_max_dev("right"),
            "left_defect": left_defect,
            "right_defect": right_defect,
            "defect_sides": defect_sides,
            "is_defect": bool(defect_sides),
        }

    def plot(self, analysis, ax=None, title=None):
        if not analysis:
            return None

        score = self.defect_score(analysis)
        tol_pct = score["tolerance_pct"]
        tol = tol_pct / 100.0
        s = np.asarray(analysis["s"], dtype=np.float64)

        col_l = np.array(cfg.STITCH_COLORS[0][::-1]) / 255.0
        col_r = np.array(cfg.STITCH_COLORS[2][::-1]) / 255.0
        yellow_color = "#E6B800"

        verdict = (
            f"DEFECT ({','.join(score['defect_sides'])})"
            if score["is_defect"]
            else "OK"
        )
        auto_title = (
            f"{verdict} | tol=±{tol_pct:.1f}% | "
            f"max dev L={score['left_max_dev_pct']:.1f}%, R={score['right_max_dev_pct']:.1f}%"
        )

        fig = None
        if ax is None:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
            panels = [("left", ax1, col_l), ("right", ax2, col_r)]
        else:
            panels = [("left", ax, col_l)]

        for side, axis, color in panels:
            d = np.asarray(analysis[side]["mean"], dtype=np.float64)
            base = np.asarray(analysis[side]["base"], dtype=np.float64)
            lo = base * (1.0 - tol)
            hi = base * (1.0 + tol)
            dmask = self._side_defect_mask(analysis, side, tol_pct)

            axis.fill_between(s, lo, hi, color=yellow_color, alpha=0.14)
            axis.plot(s, hi, color=yellow_color, linewidth=1.8, label=f"+{tol_pct:.1f}% bound")
            axis.plot(s, lo, color=yellow_color, linewidth=1.8, label=f"-{tol_pct:.1f}% bound")
            axis.plot(s, base, color="0.45", linestyle="--", linewidth=1.1, label="baseline")
            axis.plot(s, d, color=color, linewidth=2.0, label=f"{side} distance (px)")

            ylo, yhi = axis.get_ylim()
            if dmask.any():
                axis.fill_between(
                    s, ylo, yhi, where=dmask, color="crimson", alpha=0.22, label="defect"
                )
            axis.set_ylim(ylo, yhi)
            axis.set_ylabel(f"{side} dist (px)")
            axis.grid(True, alpha=0.4)
            axis.legend(loc="upper right")

        panels[0][1].set_title(title or auto_title)
        panels[-1][1].set_xlim(cfg.valid_s_lo, cfg.valid_s_hi)
        panels[-1][1].set_xlabel("normalized arc length along seam (s)")

        if fig is None:
            fig = panels[0][1].figure
        else:
            fig.tight_layout()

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
        tol_pct = float(cfg.deviation_tolerance_pct)
        tol = tol_pct / 100.0
        deviation = {"left": [], "right": [], "corridors": {}}

        for idx, side in ((0, "left"), (2, "right")):
            segments = []
            mask = np.asarray(stitch_masks[idx]) > 0
            if mask.any() and analysis is not None:
                s = np.asarray(analysis["s"], dtype=np.float64)
                loc = (s >= cfg.localize_s_lo) & (s <= cfg.localize_s_hi)
                pts_side = np.asarray(analysis[side]["pts"], dtype=np.float64)
                c_pts = np.asarray(analysis["center_pts"], dtype=np.float64)
                base = np.asarray(analysis[side]["base"], dtype=np.float64)
                vec = pts_side - c_pts
                unit = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12)
                corridor_lo = c_pts + (base * (1.0 - tol))[:, None] * unit
                corridor_hi = c_pts + (base * (1.0 + tol))[:, None] * unit
                if loc.any():
                    deviation["corridors"][side] = (corridor_lo[loc], corridor_hi[loc])

                defect = self._side_defect_mask(analysis, side, tol_pct)

                contours, _ = cv2.findContours(
                    mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
                )
                for cnt in contours:
                    cnt = cnt.reshape(-1, 2)
                    if defect.any():
                        diff = cnt[:, None, :].astype(np.float64) - pts_side[None, :, :]
                        nearest = np.argmin(np.sum(diff * diff, axis=2), axis=1)
                        defect_here = defect[nearest]
                    else:
                        defect_here = np.zeros(len(cnt), dtype=bool)

                    for k in range(len(cnt) - 1):
                        ok = not (defect_here[k] or defect_here[k + 1])
                        segments.append((tuple(cnt[k]), tuple(cnt[k + 1]), ok))
            deviation[side] = segments
        return deviation

    def draw_deviation(self, img, deviation, ok_color=(0, 255, 0),
                       bad_color=(0, 0, 255), corridor_color=(0, 255, 255),
                       thickness=4, corridor_thickness=2):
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
                        canvas, [pts], False, corridor_color, corridor_thickness, cv2.LINE_AA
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
    score = sa.defect_score(analysis)
    plot_img = sa.plot(analysis)
    vis = sa.draw_overlay(img, res_seg["stitch_masks"])
    deviation = sa.check_deviation(res_seg["stitch_masks"], analysis)
    res_img = sa.draw_deviation(img, deviation)

    ret = {
        "res_img": res_img,
        "mask_all": mask_all,
        "overlay": vis,
        "plot": plot_img,
        "score": score,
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

