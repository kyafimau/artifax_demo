import cv2
import numpy as np
import onnxruntime as ort


DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


class SegformerONNX:
    def __init__(self, onnx_path, inps, device="cpu"):
        providers = ["CPUExecutionProvider"] if device == "cpu" else ["CUDAExecutionProvider"]
        self.session = ort.InferenceSession(onnx_path, providers=providers)

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        out_shape = self.session.get_outputs()[0].shape
        self.out_h = out_shape[2] if isinstance(out_shape[2], int) else None
        self.out_w = out_shape[3] if isinstance(out_shape[3], int) else None

        self.target_h, self.target_w = inps

        shp = self.session.get_inputs()[0].shape
        onnx_hw = (shp[2], shp[3])
        if all(isinstance(v, int) for v in onnx_hw) and tuple(inps) != onnx_hw:
            raise ValueError(
                "inps %s does not match ONNX input %s" % (tuple(inps), onnx_hw)
            )

    def preprocess(self, img):
        orig_h, orig_w = img.shape[:2]

        scale = min(self.target_w / orig_w, self.target_h / orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)

        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        padded = np.zeros((self.target_h, self.target_w, 3), dtype=np.float32)
        padded[:new_h, :new_w] = rgb
        padded = (padded - DEFAULT_MEAN) / DEFAULT_STD

        tensor = padded.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)

        meta = {
            "orig_h": orig_h,
            "orig_w": orig_w,
            "new_h": new_h,
            "new_w": new_w,
        }
        return tensor, meta

    def postprocess(self, logits, meta):
        logits = logits[0]

        if logits.shape[1] != self.target_h or logits.shape[2] != self.target_w:
            upsampled = np.zeros((logits.shape[0], self.target_h, self.target_w), dtype=np.float32)
            for c in range(logits.shape[0]):
                upsampled[c] = cv2.resize(
                    logits[c], (self.target_w, self.target_h),
                    interpolation=cv2.INTER_LINEAR,
                )
            logits = upsampled

        pred = np.argmax(logits, axis=0).astype(np.uint8)
        new_h, new_w = meta["new_h"], meta["new_w"]
        pred = pred[:new_h, :new_w]

        mask = cv2.resize(
            pred, (meta["orig_w"], meta["orig_h"]),
            interpolation=cv2.INTER_NEAREST,
        )

        return mask.astype(np.uint8)

    def process(self, img):
        tensor, meta = self.preprocess(img)
        outputs = self.session.run([self.output_name], {self.input_name: tensor})
        mask = self.postprocess(outputs[0], meta)
        return mask