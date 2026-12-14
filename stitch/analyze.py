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

    @staticmethod
    def _sustained_mask(flags, window, frac):
        flags = np.asarray(flags, dtype=bool)
        if not flags.any():
            return flags
        w = max(1, min(int(window), len(flags)))
        kernel = np.ones(w, dtype=np.float64)
        count = np.convolve(flags.astype(np.float64), kernel, mode="same")
        denom = np.convolve(np.ones(len(flags), dtype=np.float64), kernel, mode="same")
        return flags & (count / np.maximum(denom, 1.0) >= frac)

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
        rw = rl + rr

        result = {
            "s": s,
            "width_median": w_med,
            "width": w_sm,
            "width_resid": rw,
            "width_resid_pct": rw / w_med * 100.0,
            "center_pts": center_r[valid],
            "left": {
                "s": s,
                "y": s,
                "mean": dl_sm,
                "raw": dl_raw,
                "resid": rl,
                "resid_pct": rl / w_med * 100.0,
                "base": bl,
                "pts": p_l[valid],
            },
            "right": {
                "s": s,
                "y": s,
                "mean": dr_sm,
                "raw": dr_raw,
                "resid": rr,
                "resid_pct": rr / w_med * 100.0,
                "base": br,
                "pts": p_r[valid],
            },
        }

        if roi is not None:
            h = np.asarray(stitch_masks[0]).shape[0]
            y0, y1 = roi[1] * h, roi[3] * h
            span = (y1 - y0) if y1 > y0 else 1.0
            for side in ("left", "right"):
                result[side]["y"] = (result[side]["pts"][:, 1] - y0) / span

        return result

    def defect_score(self, analysis):
        if not analysis:
            return None

        s = np.asarray(analysis["s"], dtype=np.float64)
        rl = np.asarray(analysis["left"]["resid"], dtype=np.float64)
        rr = np.asarray(analysis["right"]["resid"], dtype=np.float64)
        rw_pct = np.asarray(analysis["width_resid_pct"], dtype=np.float64)
        w_med = float(analysis["width_median"])

        sl = float(rl.std())
        sr = float(rr.std())
        s_hi = max(sl, sr)
        s_lo = min(sl, sr)
        asym = s_hi / (s_lo + 1e-6)
        excess_pct = float(np.sqrt(max(0.0, s_hi * s_hi - s_lo * s_lo)) / w_med * 100.0)
        suspect = "left" if sl >= sr else "right"

        loc = (s >= cfg.localize_s_lo) & (s <= cfg.localize_s_hi)
        if loc.any():
            w_min_pct = float(rw_pct[loc].min())
            w_max_pct = float(rw_pct[loc].max())
        else:
            w_min_pct = float(rw_pct.min())
            w_max_pct = float(rw_pct.max())

        asym_defect = (asym >= cfg.defect_asym_threshold) and (
            excess_pct >= cfg.defect_excess_pct
        )

        w_flags = (
            (rw_pct < -cfg.defect_width_in_pct) | (rw_pct > cfg.defect_width_out_pct)
        ) & loc
        w_sustained = self._sustained_mask(
            w_flags, cfg.deviation_window, cfg.deviation_frac
        )
        width_defect = bool(w_sustained.any())

        is_defect = bool(asym_defect or width_defect)
        if asym_defect:
            defect_sides = [suspect]
        elif width_defect:
            defect_sides = ["left", "right"]
        else:
            defect_sides = []

        return {
            "left_std": sl,
            "right_std": sr,
            "asymmetry": float(asym),
            "excess_pct": excess_pct,
            "score": float(asym * excess_pct),
            "width_median": w_med,
            "width_min_pct": w_min_pct,
            "width_max_pct": w_max_pct,
            "suspect_side": suspect if is_defect else None,
            "defect_sides": defect_sides,
            "asym_defect": bool(asym_defect),
            "width_defect": bool(width_defect),
            "is_defect": is_defect,
        }

    def _side_defect_mask(self, analysis, score, side):
        s = np.asarray(analysis["s"], dtype=np.float64)
        loc = (s >= cfg.localize_s_lo) & (s <= cfg.localize_s_hi)
        defect = np.zeros(len(s), dtype=bool)
        if not score or not score["is_defect"]:
            return defect

        if score["asym_defect"] and side == score["suspect_side"]:
            other = "right" if side == "left" else "left"
            r_side = np.asarray(analysis[side]["resid"], dtype=np.float64)
            s_ok = float(np.asarray(analysis[other]["resid"], dtype=np.float64).std()) + 1e-6
            z = r_side / s_ok
            raw = ((z < -cfg.deviation_z_in) | (z > cfg.deviation_z_out)) & loc
            defect |= self._sustained_mask(
                raw, cfg.deviation_window, cfg.deviation_frac
            )

        if score["width_defect"]:
            rw_pct = np.asarray(analysis["width_resid_pct"], dtype=np.float64)
            raw_w = (
                (rw_pct < -cfg.defect_width_in_pct)
                | (rw_pct > cfg.defect_width_out_pct)
            ) & loc
            defect |= self._sustained_mask(
                raw_w, cfg.deviation_window, cfg.deviation_frac
            )

        return defect

    def plot(self, analysis, ax=None, title=None):
        if not analysis:
            return None

        score = self.defect_score(analysis)
        s = np.asarray(analysis["s"], dtype=np.float64)
        rl_pct = np.asarray(analysis["left"]["resid_pct"], dtype=np.float64)
        rr_pct = np.asarray(analysis["right"]["resid_pct"], dtype=np.float64)
        rw_pct = np.asarray(analysis["width_resid_pct"], dtype=np.float64)

        col_l = np.array(cfg.STITCH_COLORS[0][::-1]) / 255.0
        col_r = np.array(cfg.STITCH_COLORS[2][::-1]) / 255.0

        verdict = (
            f"DEFECT ({','.join(score['defect_sides'])})"
            if score["is_defect"]
            else "OK"
        )
        auto_title = (
            f"{verdict} | asym={score['asymmetry']:.2f}, "
            f"exc={score['excess_pct']:.2f}%, Wmin={score['width_min_pct']:.1f}%"
        )

        fig = None
        if ax is None:
            fig, (ax1, ax2) = plt.subplots(
                2, 1, figsize=(9, 6.5), sharex=True, gridspec_kw={"height_ratios": [1, 1]}
            )
        else:
            ax1 = ax
            ax2 = None

        ax1.plot(s, rl_pct, color=col_l, linewidth=1.8, label="left (% W)")
        ax1.plot(s, rr_pct, color=col_r, linewidth=1.8, label="right (% W)")
        ax1.plot(
            s, rw_pct, color="0.35", linestyle="--", linewidth=1.3, label="width L+R (% W)"
        )
        ax1.axhline(0.0, color="0.5", linewidth=0.8)
        ax1.set_ylabel("residual (% of width)")
        ax1.set_title(title or auto_title)
        ax1.grid(True, alpha=0.4)
        ax1.legend(loc="upper right")

        if ax2 is not None:
            s_ok = min(score["left_std"], score["right_std"]) + 1e-6
            z_l = np.asarray(analysis["left"]["resid"], dtype=np.float64) / s_ok
            z_r = np.asarray(analysis["right"]["resid"], dtype=np.float64) / s_ok
            ax2.plot(s, z_l, color=col_l, linewidth=1.8, label="left z")
            ax2.plot(s, z_r, color=col_r, linewidth=1.8, label="right z")
            ax2.axhline(
                -cfg.deviation_z_in,
                color="crimson",
                linestyle="--",
                linewidth=1.2,
                label=f"inward (-{cfg.deviation_z_in:.1f})",
            )
            ax2.axhline(
                cfg.deviation_z_out,
                color="darkorange",
                linestyle="--",
                linewidth=1.2,
                label=f"outward (+{cfg.deviation_z_out:.1f})",
            )
            ax2.axhline(0.0, color="0.5", linewidth=0.8)

            ylo, yhi = ax2.get_ylim()
            for side in score["defect_sides"]:
                dmask = self._side_defect_mask(analysis, score, side)
                if dmask.any():
                    ax2.fill_between(
                        s,
                        ylo,
                        yhi,
                        where=dmask,
                        color="crimson",
                        alpha=0.15,
                    )
            ax2.set_ylim(ylo, yhi)

            ax2.set_xlim(cfg.valid_s_lo, cfg.valid_s_hi)
            ax2.set_xlabel("normalized arc length along seam (s)")
            ax2.set_ylabel("z-score (r / healthy std)")
            ax2.grid(True, alpha=0.4)
            ax2.legend(loc="upper right")
            fig.tight_layout()
        else:
            ax1.set_xlim(cfg.valid_s_lo, cfg.valid_s_hi)
            ax1.set_xlabel("normalized arc length along seam (s)")

        if fig is None:
            fig = ax1.figure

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
        score = self.defect_score(analysis)
        deviation = {}

        for idx, side in ((0, "left"), (2, "right")):
            segments = []
            mask = np.asarray(stitch_masks[idx]) > 0
            if mask.any() and analysis is not None:
                pts_side = np.asarray(analysis[side]["pts"], dtype=np.float64)
                defect = self._side_defect_mask(analysis, score, side)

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

