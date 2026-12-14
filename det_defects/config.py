import os
import torch


DET_MODEL_PATH = os.path.join("models", "rfdetr_s768_ft.onnx")
UAD_MODEL_PATH = os.path.join("models", "dinomaly.onnx")

CLASS_NAMES = {
    0: "scratch",
    1: "dirt",
    2: "mark",
    3: "cut",
    4: "hole",
}

CLASS_COLORS = {
    0: (0, 0, 255),    # scratch - red
    1: (0, 128, 255),  # dirt - orange
    2: (0, 255, 255),  # mark - yellow
    3: (255, 0, 0),    # cut - blue
    4: (255, 0, 255),  # hole - magenta
}

device = "cuda" if torch.cuda.is_available() else "cpu"
det_conf = 0.3
det_nms_iou_thre = 0.5

# uad
pixel_threshold=0.1054
pixel_min=0.0669
pixel_max=0.4507

uad_def_thre = 0.65

uad_contour_min_area_frac = 0.003
uad_contour_color = (0, 0, 0)
uad_contour_thickness = 4

mask_erode_size = 16
