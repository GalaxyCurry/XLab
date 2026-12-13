# -*- coding: utf-8 -*-
"""能谱曲线绘制。"""
import numpy as np
from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen


def plot_curve_image(x, y, title="", width=900, height=520):
    """用 QPainter 绘制曲线图，返回 QImage。"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    image = QImage(int(width), int(height), QImage.Format.Format_RGB32)
    image.fill(QColor(250, 250, 252))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    left, right, top, bottom = 72, 36, 52, 64
    plot_w = width - left - right
    plot_h = height - top - bottom

    painter.setPen(QPen(QColor(200, 205, 212), 1))
    for i in range(6):
        y_line = top + plot_h * i / 5.0
        painter.drawLine(QPointF(left, y_line), QPointF(left + plot_w, y_line))
        x_line = left + plot_w * i / 5.0
        painter.drawLine(QPointF(x_line, top), QPointF(x_line, top + plot_h))

    painter.setPen(QPen(QColor(60, 64, 72), 1.6))
    painter.drawLine(QPointF(left, top), QPointF(left, top + plot_h))
    painter.drawLine(QPointF(left, top + plot_h), QPointF(left + plot_w, top + plot_h))

    if x.size > 1 and y.size == x.size:
        x_min, x_max = float(x.min()), float(x.max())
        y_max = float(y.max()) if float(y.max()) > 0 else 1.0
        if x_max - x_min < 1e-9:
            x_max = x_min + 1.0
        px = left + (x - x_min) / (x_max - x_min) * plot_w
        py = top + plot_h - np.clip(y, 0.0, None) / y_max * plot_h
        path = QPainterPath(QPointF(float(px[0]), float(py[0])))
        for i in range(1, x.size):
            path.lineTo(float(px[i]), float(py[i]))
        painter.setPen(QPen(QColor(30, 110, 220), 2.0))
        painter.drawPath(path)

    painter.setPen(QPen(QColor(40, 44, 52), 1))
    painter.drawText(QPointF(left, top - 22), title)
    painter.drawText(QPointF(left, height - 22),
                     "keV: %.1f - %.1f" % (float(x.min()) if x.size else 0.0,
                                           float(x.max()) if x.size else 0.0))
    painter.drawText(QPointF(left + plot_w - 96, height - 22), "光子数 (a.u.)")
    painter.end()
    return image



