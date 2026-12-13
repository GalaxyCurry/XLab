# -*- coding: utf-8 -*-
"""切面灰度/叠加/窗宽窗位图像合成。"""
import numpy as np
from PySide6.QtGui import QImage

from ..deps import SCIPY_AVAILABLE, ndi
from ..utils import normalize_to_u8


def compose_slice_image(data, overlay, row_mm, col_mm, window=None):
    """把一层切面转成 QImage（可选分割叠加、窗宽窗位）。

    row_mm / col_mm 是行、列方向的体素间距；间距不等时按最小间距等比拉伸，
    保证解剖比例正确。window=(中心, 宽度) 时按 CT 窗宽窗位映射灰阶。
    返回 (image, scale_row, scale_col)，用于鼠标坐标反算。
    """
    plane = np.asarray(data, dtype=np.float32)
    base = min(float(row_mm), float(col_mm))
    if base <= 0:
        base = 1.0
    scale_row = max(float(row_mm) / base, 1e-6)
    scale_col = max(float(col_mm) / base, 1e-6)

    mask = None
    if overlay is not None:
        candidate = np.asarray(overlay, dtype=bool)
        if candidate.shape == plane.shape:
            mask = candidate

    if abs(scale_row - 1.0) > 1e-3 or abs(scale_col - 1.0) > 1e-3:
        if SCIPY_AVAILABLE:
            plane = ndi.zoom(plane, (scale_row, scale_col), order=1)
            if mask is not None:
                mask = ndi.zoom(mask.astype(np.uint8), (scale_row, scale_col),
                                order=0).astype(bool)
        else:
            rows = np.clip((np.arange(int(round(plane.shape[0] * scale_row)))
                            / scale_row).astype(int), 0, plane.shape[0] - 1)
            cols = np.clip((np.arange(int(round(plane.shape[1] * scale_col)))
                            / scale_col).astype(int), 0, plane.shape[1] - 1)
            plane = plane[np.ix_(rows, cols)]
            if mask is not None:
                mask = mask[np.ix_(rows, cols)]

    gray = np.ascontiguousarray(normalize_to_u8(plane))
    if window is not None:
        center, width = float(window[0]), max(float(window[1]), 1e-6)
        low = center - width / 2.0
        high = center + width / 2.0
        gray = np.clip((plane - low) / (high - low) * 255.0,
                       0, 255).astype(np.uint8)
        gray = np.ascontiguousarray(gray)
    if mask is not None and mask.shape == gray.shape:
        rgb = np.dstack([gray, gray, gray])
        rgb[mask] = (255, 70, 70)
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        height, width = rgb.shape[:2]
        image = QImage(rgb.data, width, height, 3 * width,
                       QImage.Format.Format_RGB888).copy()
    else:
        height, width = gray.shape
        image = QImage(gray.data, width, height, width,
                       QImage.Format.Format_Grayscale8).copy()
    return image, scale_row, scale_col



