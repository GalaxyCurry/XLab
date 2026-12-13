# -*- coding: utf-8 -*-
"""二维测量视图。"""
import numpy as np
from PySide6.QtCore import QRectF, QTimer, Qt
from PySide6.QtGui import QBrush, QColor, QPen
from PySide6.QtWidgets import (
    QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView,
)


class MeasureGraphicsView(QGraphicsView):
    """支持两点测距的二维视图。"""

    def __init__(self, scene, parent=None):
        super().__init__(scene, parent)
        self.measure_enabled = False
        self.pixel_spacing_mm = (0.3, 0.3)
        self._points = []
        self._items = []

    def set_measure_enabled(self, enabled):
        self.measure_enabled = bool(enabled)
        if self.measure_enabled:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            self.setCursor(Qt.CursorShape.ArrowCursor)
        self._points = []

    def clear_measurements(self):
        scene = self.scene()
        for item in self._items:
            try:
                if scene is not None and item.scene() is scene:
                    scene.removeItem(item)
            except RuntimeError:
                pass  # 场景已整体清空，底层对象已释放
        self._items = []
        self._points = []

    def mousePressEvent(self, event):
        if self.measure_enabled and event.button() == Qt.MouseButton.LeftButton:
            point = self.mapToScene(event.position().toPoint())
            self._points.append(point)
            if len(self._points) == 2:
                self._draw_measurement(self._points[0], self._points[1])
                self._points = []
            return
        super().mousePressEvent(event)

    def spacing_xy(self):
        value = self.pixel_spacing_mm
        if isinstance(value, (tuple, list)):
            return float(value[0]), float(value[1])
        return float(value), float(value)

    def fit_scene(self):
        rect = self.scene().sceneRect() if self.scene() is not None else QRectF()
        if not rect.isEmpty() and self.viewport().width() > 0:
            self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self.fit_scene)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_scene()

    def _draw_measurement(self, start, end):
        scene = self.scene()
        if scene is None:
            return
        pen = QPen(QColor(255, 210, 60), 2)
        line = scene.addLine(start.x(), start.y(), end.x(), end.y(), pen)
        spacing_x, spacing_y = self.spacing_xy()
        length_mm = float(np.hypot((end.x() - start.x()) * spacing_x,
                                   (end.y() - start.y()) * spacing_y))
        label = QGraphicsSimpleTextItem("%.1f mm" % length_mm)
        label.setBrush(QBrush(QColor(255, 230, 120)))
        label.setPos((start.x() + end.x()) / 2.0, (start.y() + end.y()) / 2.0)
        scene.addItem(label)
        self._items.extend([line, label])



