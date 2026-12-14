import cv2
import numpy as np
import onnxruntime as ort

from PIL import Image
from pathlib import Path


class PostProcess:
    def __init__(self, pixel_threshold, pixel_min, pixel_max):
        self.pixel_threshold = float(np.ravel(pixel_threshold)[0])
        self.pixel_min = float(np.ravel(pixel_min)[0])
        self.pixel_max = float(np.ravel(pixel_max)[0])

    def forward(self, anomaly_map: np.ndarray) -> np.ndarray:
        anomaly_map = ((anomaly_map - self.pixel_threshold)
                    / (self.pixel_max - self.pixel_min)) + 0.5
        return np.clip(anomaly_map, 0.0, 1.0)


class UADProcessor:
    def __init__(
            self, model_path, 
            pixel_threshold, pixel_min, pixel_max,
            defect_thre, device="cpu"):
        self.downscale_c = 0
        self.defect_thre = defect_thre

        self.model = ONNXInferencer(
            model_path, pixel_threshold, pixel_min, pixel_max, device
        )

    def get_score(self, score_map, binary_mask, 
            top_percent, min_pixels, max_pixels):
        
        values = score_map[binary_mask > 0]
        
        area = len(values)
        if area == 0:
            return 0.0, 0
        
        top_k = int(area * top_percent)
        top_k = max(min_pixels, min(top_k, max_pixels, area))
        
        top_values = np.partition(values, -top_k)[-top_k:]
        score = float(top_values.mean())

        return score, area

    def process(self, image, bg_mask=None):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = image.shape[:2]
        
        anomaly_map = self.model.predict(image)
        anomaly_map = self.align_map(anomaly_map, orig_w, orig_h)

        if bg_mask is not None and bg_mask.ndim == 2 and bg_mask.shape == (orig_h, orig_w):
            anomaly_map *= bg_mask

        anomaly_mask = anomaly_map > self.defect_thre
        anomaly_map[~anomaly_mask] = 0

        return anomaly_map

    @staticmethod
    def align_map(anomaly_map, orig_w, orig_h):
        map_h, map_w = anomaly_map.shape[:2]
        side = max(orig_w, orig_h)

        pad_left = (side - orig_w) // 2
        pad_top = (side - orig_h) // 2

        sx = map_w / side
        sy = map_h / side

        x1 = int(round(pad_left * sx))
        x2 = int(round((pad_left + orig_w) * sx))
        y1 = int(round(pad_top * sy))
        y2 = int(round((pad_top + orig_h) * sy))
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(map_w, x2), min(map_h, y2)

        region = anomaly_map[y1:y2, x1:x2]

        return cv2.resize(region, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


class ONNXInferencer:
    def __init__(
            self, path: str | Path, 
            pixel_threshold, pixel_min, pixel_max,
            device: str = "cpu", im_size: int = 392
        ):
        self.im_size = im_size
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        providers = (
            ["CUDAExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        )
        self._onnx_session = ort.InferenceSession(str(path), providers=providers)
        self.inputs = self._onnx_session.get_inputs()
        self.outputs = self._onnx_session.get_outputs()

        self.postprocess = PostProcess(pixel_threshold, pixel_min, pixel_max)

    def preprocess_image(self, image: np.ndarray | Image.Image | str | Path) -> np.ndarray:
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        if isinstance(image, Image.Image):
            image = np.asarray(image)

        image = np.ascontiguousarray(image)
        h, w = image.shape[:2]

        side = max(h, w)
        pad_left = (side - w) // 2
        pad_top = (side - h) // 2
        image = cv2.copyMakeBorder(
            image,
            pad_top, side - h - pad_top,
            pad_left, side - w - pad_left,
            cv2.BORDER_CONSTANT, value=0,
        )
        image = Image.fromarray(image).resize(
            (self.im_size, self.im_size), Image.Resampling.BILINEAR
        )
        image = np.asarray(image)

        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        return np.ascontiguousarray(image.transpose(2, 0, 1)[None])

    @staticmethod
    def _resize_align_corners(m, out_h, out_w):
        in_h, in_w = m.shape
        ys = np.linspace(0, in_h - 1, out_h)
        xs = np.linspace(0, in_w - 1, out_w)
        y0 = np.floor(ys).astype(np.int64)
        x0 = np.floor(xs).astype(np.int64)
        y1 = np.minimum(y0 + 1, in_h - 1)
        x1 = np.minimum(x0 + 1, in_w - 1)
        wy = (ys - y0).astype(np.float32)[:, None]
        wx = (xs - x0).astype(np.float32)[None, :]

        Ia = m[y0][:, x0]
        Ib = m[y0][:, x1]
        Ic = m[y1][:, x0]
        Id = m[y1][:, x1]
        return (Ia * (1 - wy) * (1 - wx) + Ib * (1 - wy) * wx
                + Ic * wy * (1 - wx) + Id * wy * wx)

    def _features_to_batch(self, data: dict, out_size: tuple[int, int]):
        en = [data["en_0"], data["en_1"]]
        de = [data["de_0"], data["de_1"]]
        maps = []
        for e, d in zip(en, de):
            num = (e * d).sum(axis=1)
            den = np.linalg.norm(e, axis=1) * np.linalg.norm(d, axis=1)
            m = 1.0 - num / np.maximum(den, 1e-8)
            m = m[0].astype(np.float32)
            m = self._resize_align_corners(m, out_size[0], out_size[1])
            maps.append(m)
        anomaly_map = np.stack(maps).mean(axis=0)[None, None]

        m = anomaly_map[0, 0]
        m = cv2.resize(m, (256, 256), interpolation=cv2.INTER_LINEAR)
        m = cv2.GaussianBlur(m, (5, 5), sigmaX=4.0)
        flat = m.reshape(-1)
        k = max(1, int(flat.shape[0] * 0.01))
        pred_score = np.sort(flat)[::-1][:k].mean()
        return pred_score, anomaly_map
    
    def predict(self, image: np.ndarray | Image.Image | str | Path, bg_mask=None):
        processed_image = self.preprocess_image(image)

        result = self._onnx_session.run(
            None, {self.inputs[0].name: processed_image}
        )
        data = {o.name: v for o, v in zip(self.outputs, result)}

        _, anomaly_map = self._features_to_batch(data, processed_image.shape[-2:])

        anomaly_map = self.postprocess.forward(anomaly_map)
        return anomaly_map[0, 0]
