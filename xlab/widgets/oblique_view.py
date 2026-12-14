# -*- coding: utf-8 -*-
"""任意角度斜切面控件。"""
import numpy as np
from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame, QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView,
)

from ..utils import *
from ..rendering.slice_image import compose_slice_image


class ObliqueView(QGraphicsView):
    """任意角度斜切面视图：拖动旋转平面，滚轮沿法向翻层，点击移动中心。"""

    anglesChanged = Signal(int, int, int)
    offsetChanged = Signal(int)
    centerChanged = Signal(int, int, int)
    pointPicked = Signal(int, int, int)

    def __init__(self, plane="cross", parent=None):
        super().__init__(parent)
        self.plane = plane
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QBrush(QColor(24, 26, 32)))
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.volume = None
        self.spacing = (1.0, 1.0, 1.0)
        self.cursor = None
        self.view_center = None      # 斜切图像的采样中心（点击不改变它）
        self.angles = (0, 0, 0)
        self.offset = 0
        self.window_center = None
        self.window_width = None
        self.pick_enabled = False
        self._drag_pos = None
        self._dragged = False
        self._col_axis = np.array([1.0, 0.0, 0.0])
        self._row_axis = np.array([0.0, 1.0, 0.0])
        self._plane_normal = np.array([0.0, 0.0, 1.0])
        self._pixel = 1.0
        self._center_mm = np.zeros(3)
        self._image_size = (256, 256)
        self._show_placeholder()

    def _show_placeholder(self):
        self.scene().clear()
        text = QGraphicsSimpleTextItem("斜切面：等待体数据…")
        text.setBrush(QBrush(QColor(150, 160, 172)))
        text.setPos(16, 16)
        self.scene().addItem(text)

    def clear(self):
        self.volume = None
        self.cursor = None
        self.view_center = None
        self._show_placeholder()

    def set_data(self, volume, spacing, cursor, angles, offset, window=None):
        old_shape = None if self.volume is None else self.volume.shape
        self.volume = None if volume is None else np.asarray(volume)
        self.spacing = tuple(float(v) for v in spacing)
        self.cursor = tuple(cursor) if cursor is not None else None
        self.angles = tuple(int(v) for v in angles)
        self.offset = int(offset)
        if window is not None:
            self.window_center, self.window_width = float(window[0]), float(window[1])
        if self.volume is None:
            self.view_center = None
            self._show_placeholder()
            return
        if old_shape != self.volume.shape or self.view_center is None:
            self.view_center = (tuple(int(v) for v in self.cursor)
                                if self.cursor is not None else None)
        self.render()

    def recenter(self, cursor=None):
        """显式把斜切图像重新居中到指定光标（点击不再自动居中）。"""
        if cursor is not None:
            self.cursor = tuple(int(v) for v in cursor)
        if self.cursor is not None:
            self.view_center = tuple(int(v) for v in self.cursor)
        if self.volume is not None:
            self.render()

    def set_window(self, center, width):
        self.window_center = float(center)
        self.window_width = max(float(width), 1.0)
        if self.volume is not None:
            self.render()

    def set_angles(self, angles):
        self.angles = tuple(int(v) for v in angles)
        if self.volume is not None:
            self.render()

    def set_offset(self, offset):
        self.offset = int(offset)
        if self.volume is not None:
            self.render()

    def set_cursor(self, cursor):
        self.cursor = tuple(cursor) if cursor is not None else None
        if self.volume is not None:
            self.render()

    def render(self):
        if self.volume is None:
            self._show_placeholder()
            return
        center = self.view_center
        if center is None:
            center = self.cursor
            if center is None:
                center = tuple(size // 2 for size in self.volume.shape)
            self.view_center = tuple(int(v) for v in center)
        data, pixel = oblique_slice(self.volume, self.spacing, center,
                                    self.angles, self.offset, size=256,
                                    plane=self.plane)
        self._pixel = pixel
        self._col_axis, self._row_axis, self._plane_normal = oblique_axes(
            self.angles, self.plane
        )
        dz, dy, dx = self.spacing
        base = np.array([center[2] * dx, center[1] * dy, center[0] * dz])
        self._center_mm = base + self.offset * self._plane_normal

        window = None
        if self.window_center is not None:
            window = (self.window_center, self.window_width)
        image, _, _ = compose_slice_image(data, None, pixel, pixel, window)
        self._image_size = (image.width(), image.height())

        self.scene().clear()
        self.scene().addPixmap(QPixmap.fromImage(image))
        self.scene().setSceneRect(0, 0, image.width(), image.height())

        pen = QPen(QColor(255, 210, 60, 220), 1.2)
        pen.setStyle(Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        row, col = self._crosshair_position()
        if (row is not None and 0.0 <= row <= image.height()
                and 0.0 <= col <= image.width()):
            self.scene().addLine(col, 0.0, col, float(image.height()), pen)
            self.scene().addLine(0.0, row, float(image.width()), row, pen)

        self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def _crosshair_position(self):
        if self.cursor is None or self._image_size[0] <= 0:
            return (None, None)
        dz, dy, dx = self.spacing
        z, y, x = self.cursor
        point = np.array([x * dx, y * dy, z * dz], dtype=np.float64)
        delta = point - self._center_mm
        x_mm = float(delta @ self._col_axis)
        y_mm = float(delta @ self._row_axis)
        half = (self._image_size[0] - 1) / 2.0
        pixel = max(float(self._pixel), 1e-9)
        return (half + y_mm / pixel, half + x_mm / pixel)

    def _scene_to_voxel(self, position):
        if self.volume is None:
            return None
        point = self.mapToScene(position)
        half = (self._image_size[0] - 1) / 2.0
        x_mm = (point.x() - half) * self._pixel
        y_mm = (point.y() - half) * self._pixel
        world = (self._center_mm + self._col_axis * x_mm
                 + self._row_axis * y_mm)
        dz, dy, dx = self.spacing
        z = int(round(world[2] / dz))
        y = int(round(world[1] / dy))
        x = int(round(world[0] / dx))
        nz, ny, nx = self.volume.shape
        if 0 <= z < nz and 0 <= y < ny and 0 <= x < nx:
            return (z, y, x)
        return None

    def set_pick_enabled(self, enabled):
        self.pick_enabled = bool(enabled)
        if self.pick_enabled:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def fit_scene(self):
        rect = self.scene().sceneRect()
        if not rect.isEmpty() and self.viewport().width() > 0:
            self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self.fit_scene)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_scene()

    def wheelEvent(self, event):
        if self.volume is not None:
            step = -2 if event.angleDelta().y() > 0 else 2
            self.offset = int(np.clip(self.offset + step, -150, 150))
            self.offsetChanged.emit(self.offset)
            self.render()
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.volume is not None:
            if self.pick_enabled:
                voxel = self._scene_to_voxel(event.position().toPoint())
                if voxel is not None:
                    self.pointPicked.emit(*voxel)
                return
            self._drag_pos = event.position().toPoint()
            self._dragged = False
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_pos is not None and self.volume is not None:
            point = event.position().toPoint()
            dx = point.x() - self._drag_pos.x()
            dy = point.y() - self._drag_pos.y()
            if abs(dx) + abs(dy) > 1:
                self._dragged = True
            self._drag_pos = point
            rx = int(np.clip(self.angles[0] + dy * 0.5, -90, 90))
            ry = int(np.clip(self.angles[1] + dx * 0.5, -90, 90))
            self.angles = (rx, ry, self.angles[2])
            self.anglesChanged.emit(*self.angles)
            self.render()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag_pos is not None:
            if not self._dragged and not self.pick_enabled:
                voxel = self._scene_to_voxel(event.position().toPoint())
                if voxel is not None:
                    self.centerChanged.emit(*voxel)
            self._drag_pos = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        super().mouseReleaseEvent(event)



