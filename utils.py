import cv2
import numpy as np


def make_crops(image, mask, maxs, intersection):
    side = int(round(maxs))
    intersection = float(intersection)
    step = int(round(intersection * side))

    if side <= 0:
        raise ValueError("maxs must be positive")
    if not 0.0 <= intersection < 1.0:
        raise ValueError(
            "intersection is a fraction of maxs: 0 <= intersection < 1"
        )
    if intersection > 0.0 and step == 0:
        raise ValueError(
            "intersection is too small: it rounds to 0 px for this maxs"
        )

    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[..., 0]
    binary = (mask > 0).astype(np.uint8)
    height, width = binary.shape

    if image is not None and np.asarray(image).shape[:2] != binary.shape:
        raise ValueError("image and mask must have the same size")

    half = side / 2.0
    boxes = []

    num, labels = cv2.connectedComponents(binary, connectivity=8)
    for label in range(1, num):
        ys, _ = np.nonzero(labels == label)
        if ys.size == 0:
            continue
        y_top = int(ys.min())
        y_bot = int(ys.max())

        y0 = y_top
        while True:
            y1 = y0 + side
            if y1 > height:
                # keep the box exactly `maxs` tall, shift it onto the image
                y1 = height
                y0 = max(0, height - side)
            strip = labels[y0:y1, :] == label

            rows = strip.any(axis=1)
            if rows.any():
                # first / last set pixel in every non-empty row of the strip
                row_min = strip.argmax(axis=1)
                row_max = width - 1 - strip[:, ::-1].argmax(axis=1)
                left = row_min[rows]
                right = row_max[rows]

                cx = float(((left + right) / 2.0).mean())

                x0 = int(round(cx - half))
                x1 = x0 + side

                # the box must cover the whole mask width of the strip
                x0 = min(x0, int(left.min()))
                x1 = max(x1, int(right.max()) + 1)

                # keep the box inside the image, preserving its width
                if x0 < 0:
                    x1 = min(x1 - x0, width)
                    x0 = 0
                if x1 > width:
                    x0 = max(0, x0 - (x1 - width))
                    x1 = width

                boxes.append((x0, y0, x1, y1))

            if y1 >= y_bot:
                break
            y0 = y1 - step

    return boxes


def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a[1:5]
    bx1, by1, bx2, by2 = box_b[1:5]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0
    return intersection / union


def apply_nms(detections, iou_threshold):
    if len(detections) <= 1:
        return detections

    detections = sorted(detections, key=lambda det: det[0], reverse=True)
    kept = []

    for det in detections:
        if all(iou(det, other) < iou_threshold for other in kept):
            kept.append(det)

    return kept