# -*- coding: utf-8 -*-
"""三维网格视图控件。"""
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView,
)

from ..deps import VTK_AVAILABLE
from ..rendering.mesh import VtkMeshRenderer, draw_axes_triad, render_mesh_image


class MeshGraphicsView(QGraphicsView):
    """三维网格显示视图：左键拖动旋转，滚轮缩放。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QBrush(QColor(12, 16, 22)))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.mesh = None
        self.volume = None
        self.volume_window = (40.0, 400.0)
        self.azimuth = 30.0
        self.elevation = 15.0
        self.zoom = 1.0
        self._last_pos = None
        self._vtk_renderer = None
        if VTK_AVAILABLE:
            try:
                self._vtk_renderer = VtkMeshRenderer()
            except Exception:
                self._vtk_renderer = None
        self._show_placeholder()

    def _show_placeholder(self, message="三维视图就绪（执行三维重建后显示模型）"):
        placeholder = QGraphicsSimpleTextItem(message)
        placeholder.setBrush(QBrush(QColor(150, 160, 172)))
        placeholder.setPos(16, 16)
        self.scene().addItem(placeholder)

    def set_mesh(self, verts, faces, normals):
        self.volume = None
        self.full_mesh = (np.asarray(verts, dtype=np.float32),
                          np.asarray(faces, dtype=np.int32),
                          np.asarray(normals, dtype=np.float32))
        self.mesh = self.full_mesh
        if self._vtk_renderer is not None:
            try:
                self._vtk_renderer.set_mesh(verts, faces, normals)
            except Exception:
                self._vtk_renderer = None
        self.azimuth, self.elevation, self.zoom = 30.0, 15.0, 1.0
        self.render()

    def set_volume(self, volume, spacing, window_center=40.0, window_width=400.0):
        """显示包含软组织和骨组织的 CT 体渲染。"""
        self.mesh = None
        self.full_mesh = None
        self.volume = (np.asarray(volume), tuple(float(v) for v in spacing))
        self.volume_window = (float(window_center), float(window_width))
        if self._vtk_renderer is not None:
            try:
                self._vtk_renderer.set_volume(
                    volume, spacing, window_center, window_width)
            except Exception:
                self._vtk_renderer = None
        self.azimuth, self.elevation, self.zoom = 30.0, 15.0, 1.0
        self.render()

    def set_volume_window(self, window_center, window_width):
        self.volume_window = (float(window_center), float(window_width))
        if self.volume is not None:
            if self._vtk_renderer is not None:
                try:
                    self._vtk_renderer.set_volume_window(
                        window_center, window_width)
                except Exception:
                    pass
            self.render()

    def clear_mesh(self):
        self.mesh = None
        self.full_mesh = None
        self.volume = None
        if self._vtk_renderer is not None:
            try:
                self._vtk_renderer.clear()
            except Exception:
                self._vtk_renderer = None
        self.scene().clear()
        self._show_placeholder()

    def render(self, fast=False):
        if self.mesh is None and self.volume is None:
            return
        width = max(64, self.viewport().width() or 640)
        height = max(64, self.viewport().height() or 640)

        image = None
        if self._vtk_renderer is not None:
            try:
                image = self._vtk_renderer.render(
                    width, height, self.azimuth, self.elevation, self.zoom,
                    fast=fast,
                )
            except Exception:
                self._vtk_renderer = None

        if image is None:
            if self.mesh is None:
                self.scene().clear()
                self._show_placeholder("当前环境不支持 VTK 体渲染")
                return
            if fast:
                width //= 2
                height //= 2
            image = render_mesh_image(self.mesh[0], self.mesh[1], self.mesh[2],
                                      width=width, height=height,
                                      azimuth_deg=self.azimuth,
                                      elevation_deg=self.elevation,
                                      zoom=self.zoom,
                                      antialias=not fast)
        self.scene().clear()
        self.scene().addPixmap(QPixmap.fromImage(image))
        self.scene().setSceneRect(0, 0, width, height)
        self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._last_pos = event.position().toPoint()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if (self._last_pos is not None
                and (self.mesh is not None or self.volume is not None)):
            point = event.position().toPoint()
            dx = point.x() - self._last_pos.x()
            dy = point.y() - self._last_pos.y()
            self._last_pos = point
            self.azimuth = (self.azimuth + dx * 0.6) % 360.0
            self.elevation = float(np.clip(self.elevation + dy * 0.6, -89.0, 89.0))
            self.render(fast=True)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._last_pos is not None:
            self._last_pos = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.render(fast=False)
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        if self.mesh is not None or self.volume is not None:
            factor = 1.1 if event.angleDelta().y() > 0 else 1.0 / 1.1
            self.zoom = float(np.clip(self.zoom * factor, 0.3, 5.0))
            self.render(fast=True)
            return
        super().wheelEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self.viewport())
        draw_axes_triad(painter, self.viewport().width(),
                        self.viewport().height(), self.azimuth, self.elevation)
        painter.end()




