# -*- coding: utf-8 -*-
"""三视图正交切面控件。"""
import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame, QGraphicsEllipseItem, QGraphicsItem, QGraphicsLineItem,
    QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView,
)

from ..utils import *
from ..rendering.slice_image import compose_slice_image


class SliceView(QGraphicsView):
    """单个正交切面视图：滚轮翻层、点击定位、十字线旋转、分割叠加。"""

    sliceChanged = Signal(str, int)
    positionClicked = Signal(int, int, int)
    rotationDelta = Signal(str, float)
    centerChanged = Signal(int, int, int)
    offsetChanged = Signal(str, int)

    def __init__(self, orientation, title, parent=None):
        super().__init__(parent)
        self.orientation = orientation  # axial / coronal / sagittal
        self.title = title
        self.plane = {"axial": "cross", "coronal": "path_u",
                      "sagittal": "path_v"}.get(orientation, "cross")
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QBrush(QColor(24, 26, 32)))
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.volume = None
        self.spacing = (1.0, 1.0, 1.0)
        self.overlay = None
        self.index = 0
        self.cursor = None          # 体素坐标 (z, y, x)
        self.window_center = None
        self.window_width = None
        self.rotation = np.eye(3)
        self.display_rotation = np.eye(3)
        self.oblique = False
        self.oblique_center = None   # 斜切图像的采样中心（点击不再改变它）
        self.offset_mm = 0.0
        self._pan_start = None
        self._pan_center = None
        self._pan_moved = False
        self._scale_row = 1.0
        self._scale_col = 1.0
        self._pixel = 1.0
        self._col_axis = np.array([1.0, 0.0, 0.0])
        self._row_axis = np.array([0.0, 1.0, 0.0])
        self._plane_normal = np.array([0.0, 0.0, 1.0])
        self._center_mm = np.zeros(3)
        self._label_item = None
        self._h_line = None
        self._v_line = None
        self._handle_item = None
        self._handle_pos = None
        self._rotate_center = None
        self._last_angle = None
        self._image_size = (0, 0)
        self._show_placeholder()

    def set_rotation(self, rotation):
        self.rotation = np.asarray(rotation, dtype=np.float64)
        self.oblique = not np.allclose(self.rotation, np.eye(3), atol=1e-4)
        if not self.oblique:
            # 回到正交切面时清除斜切采样中心，下次旋转重新以当前光标为中心
            self.oblique_center = None
        if self.volume is not None:
            self.render()

    def set_display_rotation(self, rotation):
        self.display_rotation = np.asarray(rotation, dtype=np.float64)
        if self.volume is not None and self.oblique:
            self.render()

    def display_basis(self):
        """显示坐标系：采样旋转叠加本视图的平面内显示补偿。"""
        return self.rotation @ self.display_rotation

    def _crosshair_angle(self):
        """采样十字线在当前显示坐标系中的屏幕角度（弧度，y 向下）。"""
        if not self.oblique:
            return 0.0
        basis = self.display_basis()
        rotation = self.rotation
        if self.plane == "path_u":
            sample = rotation[:, 0]
            x_axis, row_axis = basis[:, 0], basis[:, 2]
        elif self.plane == "path_v":
            sample = rotation[:, 1]
            x_axis, row_axis = basis[:, 1], basis[:, 2]
        else:
            sample = rotation[:, 0]
            x_axis, row_axis = basis[:, 0], basis[:, 1]
        return float(np.arctan2(float(sample @ row_axis),
                                float(sample @ x_axis)))

    def set_offset(self, offset_mm):
        self.offset_mm = float(np.clip(offset_mm, -150.0, 150.0))
        if self.volume is not None and self.oblique:
            self.render()

    # ------------------------- 数据与切片 -------------------------
    def max_index(self):
        if self.volume is None:
            return 1
        return {
            "axial": self.volume.shape[0],
            "coronal": self.volume.shape[1],
            "sagittal": self.volume.shape[2],
        }[self.orientation]

    def update_data(self, volume, spacing, overlay=None, reset=False):
        old_shape = None if self.volume is None else self.volume.shape
        self.volume = None if volume is None else np.asarray(volume)
        self.spacing = tuple(float(v) for v in spacing)
        self.overlay = overlay
        if self.volume is None:
            self.index = 0
            self.cursor = None
            self.oblique_center = None
            self._show_placeholder()
            return
        if old_shape != self.volume.shape:
            self.oblique_center = None
        if reset or self.index >= self.max_index():
            self.index = int(self.max_index() // 2)
        self.render()

    def set_index(self, index, emit=True):
        if self.volume is None:
            return
        index = int(np.clip(int(index), 0, self.max_index() - 1))
        changed = index != self.index
        self.index = index
        self.render()
        if changed and emit:
            self.sliceChanged.emit(self.orientation, index)

    def set_cursor(self, cursor):
        self.cursor = tuple(int(v) for v in cursor) if cursor is not None else None
        if self.volume is not None:
            # 斜切图像固定在自己的采样中心，移动光标只更新十字线
            self._update_crosshair()

    def set_window(self, center, width):
        self.window_center = float(center)
        self.window_width = max(float(width), 1.0)
        if self.volume is not None:
            self.render()

    def clear(self):
        self.volume = None
        self.overlay = None
        self.cursor = None
        self._show_placeholder()

    def _show_placeholder(self):
        self._label_item = None
        self._h_line = None
        self._v_line = None
        self._handle_item = None
        self._handle_pos = None
        self._rotate_center = None
        self._last_angle = None
        self._image_size = (0, 0)
        self.scene().clear()
        text = QGraphicsSimpleTextItem("等待 CT / 体模数据…")
        text.setBrush(QBrush(QColor(150, 160, 172)))
        text.setPos(16, 16)
        self.scene().addItem(text)

    def info_text(self):
        if self.volume is None:
            return self.title
        return "%s   %d/%d" % (self.title, self.index + 1, self.max_index())

    def _slice_plane(self):
        """返回 (二维数据, 分割, 行间距, 列间距)。"""
        if self.orientation == "axial":
            plane = self.volume[self.index]
            overlay = None if self.overlay is None else self.overlay[self.index]
            return plane, overlay, self.spacing[1], self.spacing[2]
        if self.orientation == "coronal":
            plane = self.volume[:, self.index, :]
            overlay = None if self.overlay is None else self.overlay[:, self.index, :]
            return plane, overlay, self.spacing[0], self.spacing[2]
        plane = self.volume[:, :, self.index]
        overlay = None if self.overlay is None else self.overlay[:, :, self.index]
        return plane, overlay, self.spacing[0], self.spacing[1]

    def _inplane_cursor(self):
        if self.cursor is None:
            return None
        z, y, x = self.cursor
        if self.orientation == "axial":
            return (y, x)
        if self.orientation == "coronal":
            return (z, x)
        return (z, y)

    # ------------------------- 绘制 -------------------------
    def render(self):
        if self.volume is None:
            self._show_placeholder()
            return
        window = None
        if self.window_center is not None:
            window = (self.window_center, self.window_width)

        if self.oblique:
            center = self.oblique_center
            if center is None:
                center = self.cursor
                if center is None:
                    center = tuple(size // 2 for size in self.volume.shape)
                self.oblique_center = tuple(int(v) for v in center)
            basis = self.display_basis()
            data, pixel = oblique_slice_rotation(
                self.volume, self.spacing, center, basis,
                self.offset_mm, size=int(max(self.volume.shape)),
                plane=self.plane,
            )
            self._pixel = pixel
            self._scale_row = 1.0
            self._scale_col = 1.0
            self._col_axis, self._row_axis, self._plane_normal = \
                oblique_axes_matrix(basis, self.plane)
            dz, dy, dx = self.spacing
            base = np.array([center[2] * dx, center[1] * dy, center[0] * dz])
            self._center_mm = base + self.offset_mm * self._plane_normal
            image, _, _ = compose_slice_image(data, None, pixel, pixel, window)
        else:
            plane, overlay, row_mm, col_mm = self._slice_plane()
            image, self._scale_row, self._scale_col = compose_slice_image(
                plane, overlay, row_mm, col_mm, window
            )

        self.scene().clear()
        self.scene().addPixmap(QPixmap.fromImage(image))
        self.scene().setSceneRect(0, 0, image.width(), image.height())
        self._image_size = (image.width(), image.height())
        self._create_overlay_items()
        self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def _create_overlay_items(self):
        width, height = self._image_size
        if width <= 0 or height <= 0:
            return
        scene = self.scene()

        pen = QPen(QColor(255, 210, 60, 220), 1.2)
        pen.setStyle(Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        h_line = QGraphicsLineItem(0, 0, width, 0)
        h_line.setPen(pen)
        h_line.setVisible(False)
        v_line = QGraphicsLineItem(0, 0, 0, height)
        v_line.setPen(pen)
        v_line.setVisible(False)
        scene.addItem(h_line)
        scene.addItem(v_line)

        handle_pen = QPen(QColor(255, 210, 60, 230), 1.4)
        handle_pen.setCosmetic(True)
        # 椭圆固定为屏幕像素大小，避免图像分辨率变化时热区/外观失真
        handle = QGraphicsEllipseItem(-5.0, -5.0, 10.0, 10.0)
        handle.setPen(handle_pen)
        handle.setBrush(QBrush(QColor(255, 210, 60, 200)))
        handle.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations,
                       True)
        handle.setToolTip("拖动旋转十字线（三视图联动）")
        handle.setVisible(False)
        scene.addItem(handle)

        self._h_line = h_line
        self._v_line = v_line
        self._handle_item = handle
        self._update_crosshair()

    def _crosshair_center(self):
        if self.oblique:
            if self.cursor is None or self._image_size[0] <= 0:
                return None
            dz, dy, dx = self.spacing
            z, y, x = self.cursor
            point = np.array([x * dx, y * dy, z * dz], dtype=np.float64)
            delta = point - self._center_mm
            x_mm = float(delta @ self._col_axis)
            y_mm = float(delta @ self._row_axis)
            half = (self._image_size[0] - 1) / 2.0
            pixel = max(float(self._pixel), 1e-9)
            return (half + y_mm / pixel, half + x_mm / pixel)
        plane = self._inplane_cursor()
        if plane is None:
            return None
        return (float(plane[0]) * self._scale_row,
                float(plane[1]) * self._scale_col)

    def _box_line(self, cx, cy, angle, width, height):
        """求过 (cx, cy)、方向 angle 的直线与图像边界的两个交点。"""
        dx = float(np.cos(angle))
        dy = float(np.sin(angle))
        candidates = []
        if abs(dx) > 1e-9:
            candidates.extend([(0.0 - cx) / dx, (width - cx) / dx])
        if abs(dy) > 1e-9:
            candidates.extend([(0.0 - cy) / dy, (height - cy) / dy])
        positive = [t for t in candidates if t > 1e-6]
        negative = [t for t in candidates if t < -1e-6]
        t_pos = min(positive) if positive else 0.0
        t_neg = max(negative) if negative else 0.0
        return (cx + t_neg * dx, cy + t_neg * dy,
                cx + t_pos * dx, cy + t_pos * dy)

    def _update_crosshair(self):
        if self._h_line is None or self._v_line is None:
            return
        center = self._crosshair_center()
        if center is None:
            self._h_line.setVisible(False)
            self._v_line.setVisible(False)
            if self._handle_item is not None:
                self._handle_item.setVisible(False)
            self._handle_pos = None
            return
        row, col = center
        width, height = self._image_size
        visible = (0.0 <= row <= height) and (0.0 <= col <= width)
        self._h_line.setVisible(visible)
        self._v_line.setVisible(visible)
        if not visible:
            if self._handle_item is not None:
                self._handle_item.setVisible(False)
            self._handle_pos = None
            return

        angle = self._crosshair_angle()
        x1, y1, x2, y2 = self._box_line(col, row, angle, width, height)
        self._h_line.setLine(x1, y1, x2, y2)
        x1, y1, x2, y2 = self._box_line(
            col, row, angle + np.pi / 2.0, width, height
        )
        self._v_line.setLine(x1, y1, x2, y2)

        if self._handle_item is not None:
            radius = min(float(width), float(height)) * 0.20
            handle_x = float(np.clip(col + radius * np.cos(angle),
                                     0.0, width))
            handle_y = float(np.clip(row + radius * np.sin(angle),
                                     0.0, height))
            self._handle_item.setPos(handle_x, handle_y)
            self._handle_item.setVisible(True)
            self._handle_pos = (handle_x, handle_y)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.scene() is not None and not self.scene().sceneRect().isEmpty():
            self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    # ------------------------- 交互 -------------------------
    def _scene_to_voxel(self, position):
        if not self.oblique or self.volume is None:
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

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.volume is not None:
            position = self.mapToScene(event.position().toPoint())
            if self._handle_pos is not None:
                hx, hy = self._handle_pos
                handle_point = self.mapFromScene(QPointF(hx, hy))
                dx = event.position().x() - handle_point.x()
                dy = event.position().y() - handle_point.y()
                if dx * dx + dy * dy <= 100.0:
                    center = self._crosshair_center()
                    if center is not None:
                        self._rotate_center = center
                        self._last_angle = np.degrees(
                            np.arctan2(position.y() - center[0],
                                       position.x() - center[1])
                        )
                    return

            if self.oblique:
                # 单击只移动十字线；拖动才平移斜切图像
                self._pan_start = position
                self._pan_center = self.oblique_center
                self._pan_moved = False
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                return

            row = position.y() / self._scale_row
            col = position.x() / self._scale_col
            rows, cols = self._slice_plane()[0].shape
            if 0 <= row < rows and 0 <= col < cols:
                row = int(row)
                col = int(col)
                if self.orientation == "axial":
                    self.positionClicked.emit(self.index, row, col)
                elif self.orientation == "coronal":
                    self.positionClicked.emit(row, self.index, col)
                else:
                    self.positionClicked.emit(row, col, self.index)
                return
        super().mousePressEvent(event)

    def _pan_oblique_center(self, delta_x, delta_y):
        """拖动斜切图像：只移动采样中心，不改变三视图光标。"""
        center = self._pan_center
        if center is None:
            center = self.oblique_center
        if center is None:
            center = tuple(size // 2 for size in self.volume.shape)
        dz, dy, dx = self.spacing
        base = np.array([center[2] * dx, center[1] * dy, center[0] * dz],
                        dtype=np.float64)
        pixel = max(float(self._pixel), 1e-9)
        world = (base - self._col_axis * (delta_x * pixel)
                 - self._row_axis * (delta_y * pixel))
        nz, ny, nx = self.volume.shape
        z = int(np.clip(round(world[2] / dz), 0, nz - 1))
        y = int(np.clip(round(world[1] / dy), 0, ny - 1))
        x = int(np.clip(round(world[0] / dx), 0, nx - 1))
        self.oblique_center = (z, y, x)
        self.render()

    def mouseMoveEvent(self, event):
        if self._rotate_center is not None and self.volume is not None:
            position = self.mapToScene(event.position().toPoint())
            angle = np.degrees(np.arctan2(position.y() - self._rotate_center[0],
                                          position.x() - self._rotate_center[1]))
            delta = (angle - self._last_angle + 180.0) % 360.0 - 180.0
            self._last_angle = angle
            if abs(delta) > 1e-3:
                self.rotationDelta.emit(self.orientation, float(delta))
            return
        if self._pan_start is not None and self.volume is not None:
            position = self.mapToScene(event.position().toPoint())
            delta_x = position.x() - self._pan_start.x()
            delta_y = position.y() - self._pan_start.y()
            if not self._pan_moved and abs(delta_x) + abs(delta_y) > 2.0:
                self._pan_moved = True
            if self._pan_moved:
                self._pan_oblique_center(delta_x, delta_y)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._rotate_center is not None:
            self._rotate_center = None
            self._last_angle = None
            return
        if self._pan_start is not None:
            if not self._pan_moved:
                voxel = self._scene_to_voxel(event.position().toPoint())
                if voxel is not None:
                    self.positionClicked.emit(*voxel)
            self._pan_start = None
            self._pan_center = None
            self._pan_moved = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        if self.volume is not None:
            if self.oblique:
                step = -2 if event.angleDelta().y() > 0 else 2
                self.offset_mm = float(np.clip(self.offset_mm + step, -150, 150))
                self.offsetChanged.emit(self.orientation, int(self.offset_mm))
                self.render()
                event.accept()
                return
            step = -1 if event.angleDelta().y() > 0 else 1
            self.set_index(self.index + step)
            event.accept()
            return
        super().wheelEvent(event)



