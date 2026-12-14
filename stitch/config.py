import os
import torch


STITCH_MODEL_PATH = os.path.join("models", "stitch_rfdetrs216_seg.onnx")
LEATHER_DETAIL_MODEL_PATH = os.path.join("models", "leather_detail_segmentation", "model.onnx")

ROI_RELATIVE = (0, 0.2, 1, 0.9)
STITCH_COLOR_1 = (200,0,0)
STITCH_COLOR_2 = (0,0,200)
STITCH_COLOR_C = (200,0,200)

STITCH_COLORS = [STITCH_COLOR_1, STITCH_COLOR_C, STITCH_COLOR_2]

device = "cuda" if torch.cuda.is_available() else "cpu"

seg_inps = 512
crop_size = 224
intersection = 0.5
linestep = 10
conf=0.5

deviation_window = 10
deviation_frac = 0.9
deviation_threshold = 2.5
deviation_y_lo = 0.1
deviation_y_hi = 0.9
detrend_degree = 2