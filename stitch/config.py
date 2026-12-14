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

arc_points = 120
smooth_sigma = 2.0
valid_s_lo = 0.08
valid_s_hi = 0.92
localize_s_lo = 0.15
localize_s_hi = 0.85

detrend_degree = 2
huber_delta = 1.2
huber_iters = 20

defect_asym_threshold = 1.40
defect_excess_pct = 0.50
defect_width_in_pct = 3.8
defect_width_out_pct = 5.0

deviation_z_in = 1.5
deviation_z_out = 3.5
deviation_window = 10
deviation_frac = 0.6