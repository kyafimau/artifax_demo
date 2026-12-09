import cv2
import numpy as np
import os
from stitching.utils import make_crops


def save_crops(image, boxes, out_dir, prefix="", digits=6, start=0, ext=".png"):
    os.makedirs(out_dir, exist_ok=True)

    paths = []
    for i, (x0, y0, x1, y1) in enumerate(boxes, start):
        crop = image[int(y0):int(y1), int(x0):int(x1)]
        path = os.path.join(out_dir, "%s%0*d%s" % (prefix, digits, i, ext))
        cv2.imwrite(path, crop)
        paths.append(path)

    return paths


def draw_boxes(image, boxes, thickness=3):
    """Draw boxes on a copy of ``image``, each box in its own colour.

    Args:
        image: source image (BGR, BGRA or grayscale).
        boxes: list of ``(x0, y0, x1, y1)`` boxes.
        thickness: rectangle line thickness, pixels.

    Returns:
        A copy of the image with the boxes drawn.
    """
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        canvas = image.copy()

    count = len(boxes)
    if count == 0:
        return canvas

    # evenly spaced hues -> distinct BGR colours
    hsv = np.zeros((count, 1, 3), np.uint8)
    hsv[:, 0, 0] = np.linspace(0, 179, count, endpoint=False).astype(np.uint8)
    hsv[:, 0, 1] = 255
    hsv[:, 0, 2] = 255
    colours = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[:, 0, :]

    for (x0, y0, x1, y1), colour in zip(boxes, colours):
        cv2.rectangle(
            canvas,
            (int(x0), int(y0)),
            (int(x1) - 1, int(y1) - 1),
            tuple(int(c) for c in colour),
            thickness,
        )

    return canvas


if __name__ == "__main__":
    img = cv2.imread(fr"C:\Users\k2.efimov\scripts\rfx_leathher\data\defects\o1\images\Image__2026-12-04__13-11-39.png")
    mask_gen = cv2.imread(fr"C:\Users\k2.efimov\scripts\rfx_leathher\data\defects\o1\mask\Image__2026-12-04__13-11-39.png", cv2.IMREAD_GRAYSCALE)
    img = cv2.bitwise_and(img, img, mask=mask_gen) 
    mask = cv2.imread(fr"C:\Users\k2.efimov\scripts\rfx_leathher\data\defects\o1\mask_line\Image__2026-12-04__13-11-39.png")

    crops = make_crops(img, mask, 224, 0.95)
    canvas = draw_boxes(img, crops, thickness=3)

    paths = save_crops(
        img,
        crops,
        fr"C:\Users\k2.efimov\scripts\rfx_leathher\data\defects\o1\crops",
    )
    print("saved crops:", len(paths))

    import matplotlib.pyplot as plt
    plt.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    plt.show()