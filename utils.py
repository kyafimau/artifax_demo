def iou(box_a, box_b):
    _, ax1, ay1, ax2, ay2 = box_a
    _, bx1, by1, bx2, by2 = box_b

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