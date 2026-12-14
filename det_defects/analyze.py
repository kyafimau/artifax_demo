import cv2
import numpy as np
import matplotlib.pyplot as plt

from models.rfdetr_onnx import RfdetrONNXDet
from models.uad import UADProcessor
from stitch.analyze import Segmentation
from det_defects import config as cfg


class DefectsPipeline:
    def __init__(self):
        self.det_conf = cfg.det_conf
        self.device = cfg.device
        self.det_nms_iou_thre = cfg.det_nms_iou_thre
        self.segmentation = Segmentation()
        self.det_model = self.prepare_det_model()
        self.uad_model = self.prepare_uad_model()

    def prepare_det_model(self):
        model = RfdetrONNXDet(
            cfg.DET_MODEL_PATH,
            device=self.device,
            det_threshold=self.det_conf,
            det_nms_iou_thre = self.det_nms_iou_thre
        )
        return model

    def prepare_uad_model(self):
        model = UADProcessor(
            cfg.UAD_MODEL_PATH,
            cfg.pixel_threshold, 
            cfg.pixel_min, cfg.pixel_max,
            cfg.uad_def_thre,
            device=self.device
        )
        return model

    def process(self, img):
        seg_results = self.segmentation.process(img, refine_stitch=False)
        mask = seg_results["mask"]
        img_masked = img.copy()
        img_masked = cv2.bitwise_and(img, img, mask=mask.astype(np.uint8))
        dets = self.det_model.process(img_masked)
        dets = [
            d for d in dets
            if mask[int((d[2] + d[4]) / 2), int((d[1] + d[3]) / 2)]
        ]

        kernel = np.ones((cfg.mask_erode_size, cfg.mask_erode_size), np.uint8)
        bg_mask = cv2.erode(mask.astype(np.uint8), kernel, iterations=1) > 0

        anomaly_map = self.uad_model.process(img_masked, bg_mask=bg_mask)

        return dets, anomaly_map


class Analyze:
    def draw_dets(self, img, dets, thickness=4, font_scale=1.1):
        canvas = img.copy()
        for det in dets:
            score, x0, y0, x1, y1, class_id = det
            color = cfg.CLASS_COLORS.get(class_id, (255, 255, 255))
            name = cfg.CLASS_NAMES.get(class_id, f"class {class_id}")
            label = f"{name} {score:.2f}"

            cv2.rectangle(
                canvas,
                (int(round(x0)), int(round(y0))),
                (int(round(x1)), int(round(y1))),
                color,
                thickness,
            )

            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2
            )
            label_y = int(y0) - th - baseline - 8
            if label_y < 0:
                label_y = int(y1) + 8

            cv2.rectangle(
                canvas,
                (int(x0), label_y),
                (int(x0) + tw + 8, label_y + th + baseline + 8),
                color,
                -1,
            )
            cv2.putText(
                canvas,
                label,
                (int(x0) + 4, label_y + th + baseline + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
        return canvas

    def draw_anomaly_map(self, img, anomaly_map, alpha=0.6, colormap=cv2.COLORMAP_JET):
        canvas = img.copy()
        norm = np.clip(anomaly_map, 0.0, 1.0)
        heat = cv2.applyColorMap((norm * 255).astype(np.uint8), colormap)
        blended = cv2.addWeighted(canvas, 1 - alpha, heat, alpha, 0)
        canvas[norm > 0] = blended[norm > 0]
        return canvas

    def draw_anomaly_contours(self, img, anomaly_map):
        h, w = img.shape[:2]
        min_area = cfg.uad_contour_min_area_frac * h * w

        canvas = img.copy()

        binary = (anomaly_map > 0).astype(np.uint8)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )

        keep = np.zeros_like(binary)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                keep[labels == i] = 255

        contours, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, cfg.uad_contour_color, cfg.uad_contour_thickness)
        
        return canvas


def main(img):
    vis = Analyze()
    anomaly_detection = DefectsPipeline()
    dets, amap = anomaly_detection.process(img)
    detection_image = vis.draw_dets(img.copy(), dets)
    amap_image = vis.draw_anomaly_map(img.copy(), amap)
    amap_results = vis.draw_anomaly_contours(img.copy(), amap)
    combined = vis.draw_anomaly_contours(detection_image.copy(), amap)

    ret = {
        "detection_results": cv2.cvtColor(detection_image, cv2.COLOR_BGR2RGB),
        "dinomaly_results": cv2.cvtColor(amap_results, cv2.COLOR_BGR2RGB),
        "dinomaly_map": cv2.cvtColor(amap_image, cv2.COLOR_BGR2RGB),
        "combined": cv2.cvtColor(combined, cv2.COLOR_BGR2RGB),
    }
    return ret


if __name__ == "__main__":
    p = DefectsPipeline()
    # im = cv2.imread(
    #     fr"C:\Users\k2.efimov\scripts\rfx_leathher\data\final\o1\images\defects\Image__2026-12-09__15-00-37.png"
    # )
    im = cv2.imread(
        fr"C:\Users\k2.efimov\scripts\rfx_leathher\data\final\o1\images\stitch_view\Image__2026-12-09__15-07-40.png"
    )

    res = main(im)

    plt.figure()
    plt.imshow(res["combined"])
    # plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    plt.show()