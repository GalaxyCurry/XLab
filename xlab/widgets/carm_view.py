# -*- coding: utf-8 -*-
"""C 臂几何面板控件。"""
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFrame, QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView,
)

from ..deps import VTK_AVAILABLE
from ..rendering.carm import CArmRenderer
from ..rendering.mesh import draw_axes_triad


class CArmView(QGraphicsView):
    """C 臂几何面板：参数变化时重绘三维示意图。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QBrush(QColor(12, 16, 22)))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.ssd = 1000.0
        self.sid = 1500.0
        self.angle = 0.0
        self.det_rx = 0.0
        self.det_ry = 0.0
        self.det_rz = 0.0
        self._renderer = None
        if VTK_AVAILABLE:
            try:
                self._renderer = CArmRenderer()
            except Exception:
                self._renderer = None
        self._show_message("C 臂几何：等待参数…")

    def _show_message(self, message):
        self.scene().clear()
        text = QGraphicsSimpleTextItem(message)
        text.setBrush(QBrush(QColor(160, 170, 182)))
        text.setPos(12, 12)
        self.scene().addItem(text)
        self.scene().setSceneRect(0, 0, max(self.viewport().width(), 200),
                                  max(self.viewport().height(), 200))

    def update_geometry(self, ssd_mm, sid_mm, angle_deg,
                        det_rx=0.0, det_ry=0.0, det_rz=0.0):
        self.ssd = float(ssd_mm)
        self.sid = float(sid_mm)
        self.angle = float(angle_deg)
        self.det_rx = float(det_rx)
        self.det_ry = float(det_ry)
        self.det_rz = float(det_rz)
        self.render()

    def set_detector_image(self, array):
        if self._renderer is None:
            return
        self._renderer.set_detector_image(array)
        self.render()

    def set_anatomy_mesh(self, verts, faces):
        if self._renderer is None:
            return
        self._renderer.set_anatomy_mesh(verts, faces)
        self.render()

    def render(self):
        if self._renderer is None:
            self._show_message("未安装 VTK，无法渲染 C 臂三维示意")
            return
        width = max(self.viewport().width(), 200)
        height = max(self.viewport().height(), 200)
        try:
            image = self._renderer.render(self.ssd, self.sid, self.angle,
                                          width, height,
                                          self.det_rx, self.det_ry, self.det_rz)
        except Exception as exc:
            self._show_message("C 臂渲染失败：%s" % exc)
            return
        self.scene().clear()
        self.scene().addPixmap(QPixmap.fromImage(image))
        self.scene().setSceneRect(0, 0, image.width(), image.height())
        self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._renderer is not None and self.isVisible():
            self.render()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self.viewport())
        draw_axes_triad(painter, self.viewport().width(),
                        self.viewport().height(), 35.0, 25.0)
        painter.end()



