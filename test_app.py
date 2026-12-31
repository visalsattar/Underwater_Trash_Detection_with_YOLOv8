from types import SimpleNamespace

import numpy as np

from app import draw_detections


def test_draws_mask_and_box():
    img = np.zeros((100, 100, 3), np.uint8)
    square = np.array([[20, 40], [60, 40], [60, 80], [20, 80]], np.float32)
    result = SimpleNamespace(
        masks=SimpleNamespace(xy=[square, np.empty((0, 2), np.float32)]),
        boxes=SimpleNamespace(data=np.array([[20, 40, 60, 80, 0.9, 9]])),
    )
    draw_detections(img, result)
    assert img[60, 40].tolist() == [102, 0, 0]  # inside the mask: tinted, not solid
    assert img[40, 40].tolist() == [255, 0, 0]  # box edge: solid
    assert img[90, 90].tolist() == [0, 0, 0]  # outside: untouched


def test_no_detections_leaves_image_unchanged():
    img = np.full((100, 100, 3), 7, np.uint8)
    draw_detections(img, SimpleNamespace(masks=None, boxes=SimpleNamespace(data=np.empty((0, 6)))))
    assert (img == 7).all()
