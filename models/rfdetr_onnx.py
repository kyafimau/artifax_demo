import cv2
import numpy as np
import onnxruntime as ort
from utils import apply_nms


DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


class RfdetrONNXBase:
    def __init__(self, onnx_path, device="cpu", mean=DEFAULT_MEAN, std=DEFAULT_STD):
        providers = (
            ["CPUExecutionProvider"]
            if device == "cpu"
            else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(onnx_path, providers=providers)

        input_info = self.session.get_inputs()[0]
        self.input_name = input_info.name
        self.input_height, self.input_width = input_info.shape[2:]

        self.num_classes = self._infer_num_classes()

        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    def _infer_num_classes(self):
        """Число реальных классов из выхода ``labels``.

        RF-DETR отдаёт ``num_classes + 1`` логитов на запрос: последний — это
        background/no-object класс, его в счёт не берём.
        """
        for out in self.session.get_outputs():
            if out.name == "labels":
                last = out.shape[-1]
                if isinstance(last, int) and last > 1:
                    return last - 1
        return None

    def preprocess(self, image):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.input_width, self.input_height))
        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        image = np.transpose(image, (2, 0, 1))
        return np.expand_dims(image, axis=0)

    @staticmethod
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    @staticmethod
    def box_cxcywh_to_xyxyn(x):
        cx, cy, w, h = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
        return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1)

    def _split_outputs(self, outputs):
        named = {o.name: out for o, out in zip(self.session.get_outputs(), outputs)}
        dets = named.get("dets")
        labels = named.get("labels")
        masks = named.get("masks")

        if dets is None or labels is None:
            for out in outputs:
                if out.ndim == 4 and masks is None:
                    masks = out
                elif out.ndim == 3:
                    if out.shape[-1] == 4 and dets is None:
                        dets = out
                    elif labels is None:
                        labels = out

        if dets is None:
            dets = outputs[0]
        if labels is None:
            labels = outputs[1]
        return dets, labels, masks

    def _decode(self, outputs, origin_height, origin_width,
                conf_threshold, max_detections):
        dets, labels, masks = self._split_outputs(outputs)

        dets = dets[0]
        prob = self.sigmoid(labels[0])
        n_classes = self.num_classes if self.num_classes else prob.shape[-1] - 1
        if prob.shape[-1] > n_classes:
            prob = prob[:, :n_classes]
        scores = prob.max(axis=1)
        class_ids = prob.argmax(axis=1)

        order = np.argsort(-scores)[:max_detections]
        scores = scores[order]
        class_ids = class_ids[order]
        dets = dets[order]
        mask_logits = masks[0][order] if masks is not None else None

        boxes = self.box_cxcywh_to_xyxyn(dets)
        boxes[:, [0, 2]] *= origin_width
        boxes[:, [1, 3]] *= origin_height

        confidence = scores > conf_threshold
        scores = scores[confidence]
        class_ids = class_ids[confidence]
        boxes = boxes[confidence]
        if mask_logits is not None:
            mask_logits = mask_logits[confidence]

        return scores, class_ids, boxes, mask_logits

    @staticmethod
    def _nms_indices(boxes, scores, iou_threshold):
        if len(boxes) == 0:
            return np.empty(0, dtype=int)

        detections = [
            [float(scores[i]), float(b[0]), float(b[1]), float(b[2]), float(b[3])]
            for i, b in enumerate(boxes)
        ]
        index_of = {id(det): i for i, det in enumerate(detections)}
        kept = apply_nms(detections, iou_threshold)
        return np.asarray([index_of[id(det)] for det in kept], dtype=int)


class RfdetrONNXDet(RfdetrONNXBase):
    def __init__(self, onnx_path, device, det_threshold, det_max_boxes=300):
        super().__init__(onnx_path, device)
        self.det_threshold = det_threshold
        self.det_max_boxes = det_max_boxes

    def postprocess(self, outputs, origin_height, origin_width,
                    confidence_threshold, max_number_boxes, nms_iou_threshold=0.7):
        scores, _, boxes, _ = self._decode(
            outputs, origin_height, origin_width,
            confidence_threshold, max_number_boxes,
        )

        preds = []
        for i in range(len(scores)):
            preds.append([
                float(scores[i]),
                float(boxes[i][0]),
                float(boxes[i][1]),
                float(boxes[i][2]),
                float(boxes[i][3]),
            ])
        preds = apply_nms(preds, nms_iou_threshold)

        return preds

    def process(self, img):
        origin_height, origin_width = img.shape[:2]
        input_image = self.preprocess(img)
        outputs = self.session.run(None, {self.input_name: input_image})
        preds = self.postprocess(
            outputs, origin_height, origin_width, self.det_threshold, self.det_max_boxes
        )
        return preds


class RfdetrONNXSeg(RfdetrONNXBase):
    def __init__(
        self,
        onnx_path,
        device="cpu",
        conf_threshold=0.5,
        nms_iou_threshold=0.5,
        max_detections=100,
        mask_threshold=0.5,
    ):
        super().__init__(onnx_path, device=device)
        self.conf_threshold = conf_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.max_detections = max_detections
        self.mask_threshold = mask_threshold

    def postprocess(self, outputs, origin_height, origin_width):
        scores, class_ids, boxes, mask_logits = self._decode(
            outputs, origin_height, origin_width,
            self.conf_threshold, self.max_detections,
        )

        keep = self._nms_indices(boxes, scores, self.nms_iou_threshold)
        scores = scores[keep]
        class_ids = class_ids[keep]
        boxes = boxes[keep]
        if mask_logits is not None:
            mask_logits = mask_logits[keep]

        predictions = []
        for i in range(len(scores)):
            detection = {
                "score": float(scores[i]),
                "label": int(class_ids[i]),
                "box": [float(v) for v in boxes[i]],
            }
            if mask_logits is not None:
                mask = self.sigmoid(mask_logits[i])
                mask = cv2.resize(
                    mask, (origin_width, origin_height), interpolation=cv2.INTER_LINEAR
                )
                detection["mask"] = mask > self.mask_threshold
            predictions.append(detection)

        return predictions

    def predict(self, image):
        """Детекции как список dict: score / label / box / mask."""
        origin_height, origin_width = image.shape[:2]
        input_image = self.preprocess(image)
        outputs = self.session.run(None, {self.input_name: input_image})
        return self.postprocess(outputs, origin_height, origin_width)

    def process(self, image):
        """Вернуть ``{номер класса: маска}``.

        Для каждого класса берётся лучшая по score детекция; ключ — номер класса
        модели (label). Этот же номер вызывающий код использует как ``side``.
        Работает для любого числа классов.
        """
        detections = self.predict(image)
        height, width = image.shape[:2]

        best = {}
        for det in detections:
            label = det["label"]
            if label < 0 or (self.num_classes is not None and label >= self.num_classes):
                continue
            if label not in best or det["score"] > best[label]["score"]:
                best[label] = det

        return {label: det["mask"].copy() for label, det in best.items()}
    

class RfdetrONNXKeypoints(RfdetrONNXBase):
    def __init__(self, onnx_path, device="cpu",
                 conf_threshold=0.3, nms_iou_threshold=0.7, max_detections=100):
        super().__init__(onnx_path, device)
        self.conf_threshold = conf_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.max_detections = max_detections

    def postprocess(self, outputs, origin_height, origin_width):
        named = {o.name: a for o, a in zip(self.session.get_outputs(), outputs)}
        dets = named["dets"][0]        # (100,4) cxcywh норм
        logits = named["labels"][0]    # (100,2)
        kps = named["keypoints"][0]    # (100,3,8)

        prob = self.sigmoid(logits)
        nc = self.num_classes if self.num_classes else prob.shape[-1] - 1
        scores = prob[:, :nc].max(axis=1)
        class_ids = prob[:, :nc].argmax(axis=1)

        order = np.argsort(-scores)[:self.max_detections]
        scores, class_ids = scores[order], class_ids[order]
        dets, kps = dets[order], kps[order]

        boxes = self.box_cxcywh_to_xyxyn(dets)
        boxes[:, [0, 2]] *= origin_width
        boxes[:, [1, 3]] *= origin_height

        keep = scores > self.conf_threshold
        scores, class_ids = scores[keep], class_ids[keep]
        boxes, kps = boxes[keep], kps[keep]

        keep = self._nms_indices(boxes, scores, self.nms_iou_threshold)
        scores, class_ids = scores[keep], class_ids[keep]
        boxes, kps = boxes[keep], kps[keep]

        x = kps[..., 0] * origin_width
        y = kps[..., 1] * origin_height
        vis = self.sigmoid(kps[..., 2])

        preds = []
        for i in range(len(scores)):
            preds.append({
                "score": float(scores[i]),
                "label": int(class_ids[i]),
                "box": [float(v) for v in boxes[i]],
                "keypoints": np.stack([x[i], y[i]], axis=-1),   # (3,2) px
                "keypoint_confidence": vis[i],                   # (3,)
                "keypoint_names": ["left", "center", "right"],
            })
        return preds

    def predict(self, image):
        h, w = image.shape[:2]
        outputs = self.session.run(None, {self.input_name: self.preprocess(image)})
        return self.postprocess(outputs, h, w)