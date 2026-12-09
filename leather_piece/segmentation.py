import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from models.segformer_onnx import SegformerONNX
from models.rfdetr_onnx import RfdetrONNXDet, RfdetrONNXKeypoints


SEG_MODEL_PATH = os.path.join(ROOT, "models", "leather_piece_segmentation", "model.onnx")
ROI_DET_MODEL_PATH = os.path.join(ROOT, "models", "lp_roi_rfdetrs512.onnx")
KPS_MODEL_PATH = os.path.join(ROOT, "models", "rfdetr_kps_576.onnx")
CORNER_COLORS = (
    (122, 0, 110), (36, 244, 255), (0, 9, 176)
)
BASE_COLOR = (10, 10, 10)


class Segmentor:
    def __init__(self, device=None, conf=0.5):
        self.crop_size = 768
        self.min_intersection = 0.1
        self.conf = conf
        self.device = device
        self.leather_detail_model = self.prepare_segmentation_model()
        self.roi_det_model = self.prepare_roi_det_model()
        self.kps_model = RfdetrONNXKeypoints(KPS_MODEL_PATH)

    def prepare_segmentation_model(self): 
        model = SegformerONNX(
            SEG_MODEL_PATH, 
            inps=(self.crop_size, self.crop_size),
            device=self.device or "cpu"
        )
        return model

    def prepare_roi_det_model(self):
        model = RfdetrONNXDet(
            ROI_DET_MODEL_PATH,
            device=self.device or "cpu",
            det_threshold=self.conf,
        )
        return model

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

    def min_bounding_rect(self, mask):
        """Повёрнутый прямоугольник минимальной площади по маске (minAreaRect)."""
        binary = (np.asarray(mask) > 0).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        return cv2.minAreaRect(contour)

    def draw_min_rect(self, img, mask, color=(0, 255, 0), thickness=3):
        canvas = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
        rect = self.min_bounding_rect(mask)
        if rect is None:
            return canvas
        box = np.round(cv2.boxPoints(rect)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [box], True, color, thickness, cv2.LINE_AA)
        return canvas

    def find_adjoining_side(self, mask, tolerance=5, long_only=True):
        """Сторона minAreaRect, вдоль которой маска идёт плотнее всего.

        Если long_only=True, рассматриваются только две длинные стороны
        прямоугольника, чтобы выравнивание шло по длинной кромке. Для каждой
        стороны берём сэмплы вдоль неё и считаем долю точек, расстояние от
        которых до ближайшего пикселя маски <= tolerance.
        """
        rect = self.min_bounding_rect(mask)
        if rect is None:
            return None

        box = cv2.boxPoints(rect).astype(np.float64)
        dist = cv2.distanceTransform(
            (np.asarray(mask) == 0).astype(np.uint8), cv2.DIST_L2, 5
        )

        lengths = np.array(
            [np.hypot(*(box[(i + 1) % 4] - box[i])) for i in range(4)]
        )
        if long_only:
            thr = (lengths.max() + lengths.min()) / 2.0
            candidates = [i for i in range(4) if lengths[i] >= thr]
        else:
            candidates = list(range(4))

        best = None
        for i in candidates:
            a, b = box[i], box[(i + 1) % 4]
            n = max(int(np.hypot(*(b - a))), 2)
            t = np.linspace(0.0, 1.0, n)[:, None]
            pts = np.round(a + t * (b - a)).astype(int)
            pts[:, 0] = np.clip(pts[:, 0], 0, dist.shape[1] - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, dist.shape[0] - 1)
            d = dist[pts[:, 1], pts[:, 0]]
            coverage = float((d <= tolerance).mean())
            if best is None or coverage > best["coverage"]:
                best = {
                    "index": i,
                    "a": a,
                    "b": b,
                    "length": float(lengths[i]),
                    "coverage": coverage,
                    "mean_dist": float(d.mean()),
                }
        return best

    def draw_adjoining_side(self, img, mask, color=(0, 0, 255), thickness=5):
        canvas = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
        side = self.find_adjoining_side(mask)
        if side is None:
            return canvas
        a = tuple(np.round(side["a"]).astype(int))
        b = tuple(np.round(side["b"]).astype(int))
        cv2.line(canvas, a, b, color, thickness, cv2.LINE_AA)
        return canvas

    def side_angle(self, mask):
        """Угол прилегающей стороны относительно горизонта, градусы (в (-90, 90])."""
        side = self.find_adjoining_side(mask)
        if side is None:
            return None
        a, b = side["a"], side["b"]
        dx, dy = b - a
        if dx < 0:
            dx, dy = -dx, -dy
        return float(np.degrees(np.arctan2(dy, dx)))

    def rotate_to_horizontal(self, img, mask, border=(0, 0, 0)):
        """Повернуть картинку и маску так, чтобы прилегающая сторона легла горизонтально.

        Возвращает (img_rot, mask_rot, angle). Холст расширяется, чтобы ничего не обрезать.
        """
        side = self.find_adjoining_side(mask)
        if side is None:
            return img.copy(), mask.copy(), 0.0

        a, b = side["a"], side["b"]
        dx, dy = b - a
        if dx < 0:
            dx, dy = -dx, -dy
        norm = np.hypot(dx, dy)
        ux, uy = dx / norm, dy / norm

        # R @ u = (1, 0): сторона ложится на ось X
        rot = np.array([[ux, uy], [-uy, ux]], dtype=np.float64)

        height, width = img.shape[:2]
        corners = np.array(
            [[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float64
        )
        tc = corners @ rot.T
        minc = tc.min(axis=0)
        maxc = tc.max(axis=0)
        new_w = int(np.ceil(maxc[0] - minc[0]))
        new_h = int(np.ceil(maxc[1] - minc[1]))

        M = np.zeros((2, 3), dtype=np.float64)
        M[:, :2] = rot
        M[:, 2] = -minc

        img_rot = cv2.warpAffine(
            img, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderValue=border
        )
        mask_rot = cv2.warpAffine(
            mask, M, (new_w, new_h), flags=cv2.INTER_NEAREST, borderValue=0
        )

        img_rot, mask_rot, rot180, flip = self._canonicalize(img_rot, mask_rot)
        self.transform = {
            "M": M,
            "size": (new_w, new_h),
            "rot180": rot180,
            "flip": flip,
        }

        angle = float(np.degrees(np.arctan2(uy, ux)))
        return img_rot, mask_rot, angle

    def to_original_points(self, points):
        """Точки в кадре mask_rot -> координаты исходного изображения.

        Отменяет трансформации в обратном порядке: flip -> rot180 -> аффинное.
        """
        M = self.transform["M"]
        W, H = self.transform["size"]
        rot180 = self.transform["rot180"]
        flip = self.transform["flip"]
        r_inv = np.linalg.inv(M[:, :2])
        t = M[:, 2]

        out = []
        for p in points:
            if p is None:
                out.append(None)
                continue
            x, y = float(p[0]), float(p[1])
            if flip:
                x = W - 1 - x
            if rot180:
                x = W - 1 - x
                y = H - 1 - y
            out.append(r_inv @ (np.array([x, y]) - t))
        return out

    def _edge_coverages(self, mask, tol=5):
        """(box, coverage) для 4 сторон minAreaRect.

        coverage[i] — доля стороны i, идущая вдоль маски (насколько кромка
        прилегает), по distance transform.
        """
        rect = self.min_bounding_rect(mask)
        if rect is None:
            return None, None
        box = cv2.boxPoints(rect).astype(np.float64)
        dist = cv2.distanceTransform(
            (np.asarray(mask) == 0).astype(np.uint8), cv2.DIST_L2, 5
        )
        cov = []
        for i in range(4):
            a, b = box[i], box[(i + 1) % 4]
            n = max(int(np.hypot(*(b - a))), 2)
            t = np.linspace(0.0, 1.0, n)[:, None]
            pts = np.round(a + t * (b - a)).astype(int)
            pts[:, 0] = np.clip(pts[:, 0], 0, dist.shape[1] - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, dist.shape[0] - 1)
            d = dist[pts[:, 1], pts[:, 0]]
            cov.append(float((d <= tol).mean()))
        return box, np.array(cov)

    def _canonicalize(self, img, mask):
        box, cov = self._edge_coverages(mask)
        if box is None:
            return img, mask, False, False

        lengths = np.array(
            [np.hypot(*(box[(i + 1) % 4] - box[i])) for i in range(4)]
        )
        thr = (lengths.max() + lengths.min()) / 2.0
        long_idx = [i for i in range(4) if lengths[i] >= thr]
        short_idx = [i for i in range(4) if lengths[i] < thr]

        rot180 = False
        if len(long_idx) == 2:
            top, bot = sorted(
                long_idx, key=lambda i: box[i][1] + box[(i + 1) % 4][1]
            )
            if cov[top] > cov[bot]:
                img = cv2.rotate(img, cv2.ROTATE_180)
                mask = cv2.rotate(mask, cv2.ROTATE_180)
                rot180 = True
                box, cov = self._edge_coverages(mask)

        flip = False
        if len(short_idx) == 2:
            left, right = sorted(
                short_idx, key=lambda i: box[i][0] + box[(i + 1) % 4][0]
            )
            if cov[left] > cov[right]:
                img = cv2.flip(img, 1)
                mask = cv2.flip(mask, 1)
                flip = True

        return img, mask, rot180, flip

    def mask_corners(self, mask, frac=0.1):
        mask = np.asarray(mask) > 0
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            return None
        x0, x1 = int(xs.min()), int(xs.max())
        bw = max(int(round(frac * (x1 - x0))), 1)

        band = (xs >= x0) & (xs <= x0 + bw)
        fy = ys[band]
        fylo, fyhi = int(fy.min()), int(fy.max())
        bh = max(int(round(frac * (fyhi - fylo))), 1)
        sel = band & (ys >= fyhi - bh) & (ys <= fyhi)
        fx, fyy = xs[sel], ys[sel]
        cut = np.array([x0 + bw, fyhi - bh], dtype=np.float64)
        i = int(np.argmax((fx - cut[0]) ** 2 + (fyy - cut[1]) ** 2))
        left_bottom = np.array([fx[i], fyy[i]], dtype=np.float64)

        band = (xs >= x1 - bw) & (xs <= x1)
        fy = ys[band]
        fylo, fyhi = int(fy.min()), int(fy.max())
        bh = max(int(round(frac * (fyhi - fylo))), 1)
        sel = band & (ys >= fyhi - bh) & (ys <= fyhi)
        fx, fyy = xs[sel], ys[sel]
        cut = np.array([x1 - bw, fyhi - bh], dtype=np.float64)
        i = int(np.argmax((fx - cut[0]) ** 2 + (fyy - cut[1]) ** 2))
        right_bottom = np.array([fx[i], fyy[i]], dtype=np.float64)

        band = (xs >= x1 - bw) & (xs <= x1)
        fy = ys[band]
        fylo, fyhi = int(fy.min()), int(fy.max())
        bh = max(int(round(frac * (fyhi - fylo))), 1)
        sel = band & (ys >= fylo) & (ys <= fylo + bh)
        fx, fyy = xs[sel], ys[sel]
        cut = np.array([x1 - bw, fylo + bh], dtype=np.float64)
        i = int(np.argmax((fx - cut[0]) ** 2 + (fyy - cut[1]) ** 2))
        right_top = np.array([fx[i], fyy[i]], dtype=np.float64)

        return left_bottom, right_bottom, right_top

    @staticmethod
    def measure_points(points):
        pts = [np.asarray(p, dtype=np.float64) for p in points if p is not None]
        distances = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]

        angle = None
        if len(pts) >= 3:
            v1, v2 = pts[0] - pts[1], pts[2] - pts[1]
            cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
            angle = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
        return distances, angle

    def set_dimensions(self, image):
        if not 0.0 <= self.min_intersection < 1.0:
            raise ValueError("min_intersection is a fraction: 0 <= min_intersection < 1")
        if self.crop_size <= 0:
            raise ValueError("crop_size must be positive")

        height, width = image.shape[:2]
        self.xs = self._axis_positions(width)
        self.ys = self._axis_positions(height)
        self.boxes = [
            (x, y, min(x + self.crop_size, width), min(y + self.crop_size, height))
            for y in self.ys
            for x in self.xs
        ]
        return self.boxes

    def _axis_positions(self, length):
        crop = self.crop_size
        if length <= crop:
            return [0]
        max_step = crop * (1.0 - self.min_intersection)
        n = int(np.ceil((length - crop) / max_step)) + 1
        step = (length - crop) / (n - 1)
        positions = [int(round(i * step)) for i in range(n)]
        positions[-1] = length - crop
        return positions

    def draw_corners(self, img, points, color=BASE_COLOR, thickness=3, radius=12, border=3):
        """Точки — цветом CORNER_COLORS с рамкой BASE_COLOR; линии — BASE_COLOR."""
        canvas = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
        pts = [np.asarray(p, dtype=np.float64) for p in points if p is not None]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(canvas, tuple(np.round(a).astype(int)),
                     tuple(np.round(b).astype(int)), color, thickness, cv2.LINE_AA)
        for i, p in enumerate(pts):
            center = (int(round(p[0])), int(round(p[1])))
            cv2.circle(canvas, center, radius + border, color, border, cv2.LINE_AA)
            cv2.circle(canvas, center, radius, CORNER_COLORS[i % len(CORNER_COLORS)], -1)
        return canvas

    def draw_distances(self, img, points, distances, color=BASE_COLOR,
                       font_scale=0.9, font_thickness=2):
        """Подписывает расстояния под серединой каждого ребра между точками."""
        canvas = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
        pts = [np.asarray(p, dtype=np.float64) for p in points if p is not None]
        for (a, b), d in zip(zip(pts[:-1], pts[1:]), distances):
            mid = ((a + b) / 2.0).astype(int)
            cv2.putText(canvas, "%d px" % round(d), (mid[0] + 5, mid[1] + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, font_thickness, cv2.LINE_AA)
        return canvas

    def draw_angle(self, img, point, angle, color=BASE_COLOR,
                   font_scale=0.9, font_thickness=2):
        """Подписывает угол рядом с точкой."""
        canvas = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
        p = np.asarray(point, dtype=np.float64)
        cv2.putText(canvas, "%.1f deg" % angle,
                    (int(round(p[0])) + 14, int(round(p[1])) - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, font_thickness, cv2.LINE_AA)
        return canvas

    def draw_pair_distance(self, img, a, b, distance, color=BASE_COLOR,
                           font_scale=0.7, font_thickness=2):
        """Линия между точками ``a`` и ``b`` и подпись расстояния в середине."""
        canvas = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        cv2.line(canvas, tuple(np.round(a).astype(int)),
                 tuple(np.round(b).astype(int)), color, 1, cv2.LINE_AA)
        mid = ((a + b) / 2.0).astype(int)
        cv2.putText(canvas, "%d px" % round(distance), (mid[0] + 5, mid[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, font_thickness, cv2.LINE_AA)
        return canvas

    @staticmethod
    def _order_along_contour(centers, contour=None):
        """Порядок центров вдоль контура маски.

        Каждый центр проецируется на ближайшую точку контура, сортировка — по
        позиции вдоль контура (работает и для невыпуклых деталей). Если контур
        не задан — жадная цепочка ближайших соседей.
        """
        n = len(centers)
        if n <= 1:
            return list(range(n))
        centers = np.asarray(centers, dtype=np.float64)

        if contour is not None and len(contour) > 0:
            cpts = contour.reshape(-1, 2).astype(np.float64)
            idx = [int(np.argmin(((cpts - c) ** 2).sum(axis=1))) for c in centers]
            return list(np.argsort(idx))

        start = int(np.argmin(centers[:, 0] + centers[:, 1]))
        order = [start]
        unvisited = set(range(n)) - {start}
        while unvisited:
            last = centers[order[-1]]
            nxt = min(unvisited, key=lambda i: float(np.linalg.norm(centers[i] - last)))
            order.append(nxt)
            unvisited.discard(nxt)
        return order

    def sliced_inference(self, img):
        boxes = self.set_dimensions(img)
        height, width = img.shape[:2]
        votes = np.zeros((height, width), dtype=np.float32)
        counts = np.zeros((height, width), dtype=np.float32)

        for box in boxes:
            x0, y0, x1, y1 = box
            img_crop = img[y0:y1, x0:x1, :]
            mask_crop = self.leather_detail_model.process(img_crop) > 0
            if mask_crop.shape != (y1 - y0, x1 - x0):
                mask_crop = cv2.resize(
                    mask_crop.astype(np.uint8), (x1 - x0, y1 - y0),
                    interpolation=cv2.INTER_NEAREST,
                ) > 0
            votes[y0:y1, x0:x1] += mask_crop
            counts[y0:y1, x0:x1] += 1

        full_mask = ((votes > counts / 2) * 255).astype(np.uint8)
        overlay = img.copy()
        overlay[full_mask > 0] = (
            overlay[full_mask > 0] * 0.5 + np.array((0, 0, 255)) * 0.5
        ).astype(np.uint8)
        overlay = self.draw_min_rect(overlay, full_mask, color=(0, 255, 0), thickness=4)
        overlay = self.draw_adjoining_side(overlay, full_mask, color=(0, 0, 255), thickness=6)
        
        return full_mask

    def process(self, img):
        mask = self.sliced_inference(img)
        img_rot, mask_rot, angle = self.rotate_to_horizontal(img, mask)
        corners = self.mask_corners(mask_rot)
        distances, corner_angle = self.measure_points(corners)

        corners_orig = self.to_original_points(corners)
        vis = self.draw_corners(img, corners_orig, thickness=3, radius=12)
        vis = self.draw_distances(vis, corners_orig, distances)
        if corner_angle is not None:
            vis = self.draw_angle(vis, corners_orig[1], corner_angle)

        # keypoints model: corners inside every ROI crop
        dets_rot = []
        for pred in self.roi_det_model.process(img_rot):
            x0, y0 = int(pred[1]), int(pred[2])
            crop_roi = img_rot[
                int(pred[2]):int(pred[4]),
                int(pred[1]):int(pred[3]), :
            ]
            for det in self.kps_model.predict(crop_roi):
                dets_rot.append(det["keypoints"] + np.array([x0, y0]))

        contours, _ = cv2.findContours(
            (mask_rot > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        contour = max(contours, key=cv2.contourArea) if contours else None

        order = self._order_along_contour([pts[1] for pts in dets_rot], contour)

        dets_orig = [np.asarray(self.to_original_points(pts)) for pts in dets_rot]
        centers = [pts[1] for pts in dets_orig]

        for pts in dets_orig:
            vis = self.draw_corners(vis, pts, thickness=2, radius=3, border=1)
            _, kp_angle = self.measure_points(pts)
            if kp_angle is not None:
                vis = self.draw_angle(vis, pts[1], kp_angle)

        for k in range(len(order) - 1):
            a, b = centers[order[k]], centers[order[k + 1]]
            vis = self.draw_pair_distance(vis, a, b, float(np.linalg.norm(a - b)))

        plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        plt.show()

    def save_rotated(self, img_path, save_dir):
        img = cv2.imread(img_path)
        mask = self.sliced_inference(img)
        img_rot, mask_rot, angle = self.rotate_to_horizontal(img, mask)
        save_path = str(Path(save_dir) / Path(img_path).name)
        cv2.imwrite(save_path, img_rot)

    def save_roi(self, img_path, save_dir):
        img = cv2.imread(img_path)
        mask = self.sliced_inference(img)
        img_rot, mask_rot, angle = self.rotate_to_horizontal(img, mask)
        preds = self.roi_det_model.process(img_rot)
        for pred in preds:
            crop_roi = img_rot[
                int(pred[2]):int(pred[4]),
                int(pred[1]):int(pred[3]), :
            ]

        save_path = str(Path(save_dir) / Path(img_path).name)
        cv2.imwrite(save_path, crop_roi)


if __name__ == "__main__":
    im = cv2.imread(
        fr"C:\Users\k2.efimov\scripts\rfx_leathher\data\defects\leather_piece\v1\data\img_dir\train\00003.jpg"
    )
    segmentor = Segmentor(device="cpu")
    results = segmentor.process(im)

    # segmentor = Segmentor(device="cpu")
    # import glob
    # import tqdm
    # imgs = glob.glob(
    #     fr"C:\Users\k2.efimov\scripts\rfx_leathher\data\defects\leather_piece\v1\data\img_dir\train\*"
    # )

    # for im_path in tqdm.tqdm(imgs):
    #     segmentor.save_roi(im_path, fr"C:\Users\k2.efimov\scripts\rfx_leathher\data\defects\leather_piece\v1\data_roi\train")