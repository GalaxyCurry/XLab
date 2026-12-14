# -*- coding: utf-8 -*-
"""通用数值、旋转、斜切和图像工具。"""
import numpy as np
from PySide6.QtGui import QImage

from .deps import SCIPY_AVAILABLE, ndi
from .accel import accelerator


# ============================ 通用数值工具 ============================
def apply_dither(image, strength=2):
    """对 QImage 做 4×4 Bayer 抖动，打散 8 位色渐变条带。"""
    rgb_image = image.convertToFormat(QImage.Format.Format_RGB888)
    width, height = rgb_image.width(), rgb_image.height()
    if width <= 0 or height <= 0:
        return image
    ptr = rgb_image.bits()
    array = np.frombuffer(ptr, dtype=np.uint8).reshape(
        height, rgb_image.bytesPerLine()
    )[:, :width * 3].reshape(height, width, 3).astype(np.int16)
    bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6],
                      [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.int16)
    pattern = np.tile(bayer, (height // 4 + 1, width // 4 + 1))[:height, :width]
    shift = max(int(strength), 1)
    array = np.clip(array + ((pattern - 8) // shift)[:, :, None],
                    0, 255).astype(np.uint8)
    contiguous = np.ascontiguousarray(array)
    return QImage(contiguous.data, width, height, 3 * width,
                  QImage.Format.Format_RGB888).copy()


def normalize_to_u8(array):
    """把任意浮点图像线性归一化到 uint8（0-255）。"""
    arr = np.asarray(array, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    lo = float(np.nanmin(arr))
    hi = float(np.nanmax(arr))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-9:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def euler_from_rotation(rotation):
    """把旋转矩阵分解成 (RX, RY, RZ) 欧拉角（ZYX 顺序，degrees）。"""
    rotation = np.asarray(rotation, dtype=np.float64)
    ry = np.rad2deg(np.arcsin(np.clip(-rotation[2, 0], -1.0, 1.0)))
    rx = np.rad2deg(np.arctan2(rotation[2, 1], rotation[2, 2]))
    rz = np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0]))
    return tuple(0.0 if abs(value) < 1e-6 else float(value)
                 for value in (rx, ry, rz))


def rotation_about_axis(axis, angle_deg):
    """绕任意轴旋转 angle_deg 的旋转矩阵。"""
    axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9:
        return np.eye(3)
    axis = axis / norm
    angle = np.deg2rad(float(angle_deg))
    skew = np.array([[0.0, -axis[2], axis[1]],
                     [axis[2], 0.0, -axis[0]],
                     [-axis[1], axis[0], 0.0]])
    return (np.eye(3) + np.sin(angle) * skew
            + (1.0 - np.cos(angle)) * (skew @ skew))


def rotation_from_euler(angles_deg):
    """由 (RX, RY, RZ) 生成旋转矩阵（ZYX 顺序）。"""
    rx, ry, rz = (np.deg2rad(float(value)) for value in angles_deg)
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rot_z @ rot_y @ rot_x


def oblique_axes_matrix(rotation, plane="cross"):
    """由旋转矩阵返回 (列方向, 行方向, 平面法向)。"""
    rotation = np.asarray(rotation, dtype=np.float64)
    u_axis = rotation[:, 0]
    v_axis = rotation[:, 1]
    normal = rotation[:, 2]
    if plane == "path_u":
        return u_axis, normal, v_axis
    if plane == "path_v":
        return v_axis, normal, u_axis
    return u_axis, v_axis, normal


def oblique_axes(angles_deg, plane="cross"):
    """返回斜切面的 (列方向, 行方向, 平面法向) 三个单位向量。"""
    return oblique_axes_matrix(rotation_from_euler(angles_deg), plane)


def oblique_slice_rotation(volume, spacing, center_voxel, rotation, offset_mm,
                           size=256, plane="cross"):
    """按旋转矩阵重采样一张任意平面。

    图像行方向与正交切面保持一致：行号增大对应沿 +row_axis 方向，
    因此未旋转时斜切图与三视图同向（不会上下颠倒）。
    """
    vol = np.asarray(volume, dtype=np.float32)
    dz, dy, dx = (float(value) for value in spacing)
    col_axis, row_axis, plane_normal = oblique_axes_matrix(rotation, plane)

    z, y, x = (int(center_voxel[0]), int(center_voxel[1]), int(center_voxel[2]))
    center = (np.array([x * dx, y * dy, z * dz], dtype=np.float64)
              + float(offset_mm) * plane_normal)
    pixel = min(dx, dy, dz)
    size = int(size)
    half = size // 2 if size % 2 == 0 else (size - 1) / 2.0
    coords = (np.arange(size) - half) * pixel

    grid_x = (center[0]
              + coords[None, :] * col_axis[0]
              + coords[:, None] * row_axis[0])
    grid_y = (center[1]
              + coords[None, :] * col_axis[1]
              + coords[:, None] * row_axis[1])
    grid_z = (center[2]
              + coords[None, :] * col_axis[2]
              + coords[:, None] * row_axis[2])

    if SCIPY_AVAILABLE:
        image = ndi.map_coordinates(
            vol, [grid_z / dz, grid_y / dy, grid_x / dx],
            order=1, mode="nearest",
        )
    else:
        iz = np.clip(np.round(grid_z / dz).astype(int), 0, vol.shape[0] - 1)
        iy = np.clip(np.round(grid_y / dy).astype(int), 0, vol.shape[1] - 1)
        ix = np.clip(np.round(grid_x / dx).astype(int), 0, vol.shape[2] - 1)
        image = vol[iz, iy, ix]
    return np.asarray(image, dtype=np.float32), float(pixel)


def oblique_slice(volume, spacing, center_voxel, angles_deg, offset_mm, size=256,
                  plane="cross"):
    """按任意欧拉角重采样一张斜切面。"""
    return oblique_slice_rotation(volume, spacing, center_voxel,
                                  rotation_from_euler(angles_deg),
                                  offset_mm, size, plane)


def _resample_volume_python(volume, spacing, target_shape=None, target_spacing=None):
    """把体数据重采样到指定网格（输出分辨率 / 体素间距）。

    target_shape / target_spacing 均按内部 (z, y, x) 顺序；
    只给其中一个时，另一个按视场不变自动推算；都为 None 时原样返回。
    """
    vol = np.asarray(volume, dtype=np.float32)
    spacing = tuple(float(s) for s in spacing)
    if vol.ndim != 3:
        raise ValueError("体数据必须是三维数组")
    if target_shape is None and target_spacing is None:
        return vol, spacing

    if target_shape is None:
        target_shape = tuple(
            max(2, int(round(vol.shape[i] * spacing[i] / float(target_spacing[i]))))
            for i in range(3)
        )
    target_shape = tuple(max(2, int(v)) for v in target_shape)
    if target_spacing is None:
        target_spacing = tuple(
            spacing[i] * vol.shape[i] / float(target_shape[i]) for i in range(3)
        )
    target_spacing = tuple(float(s) for s in target_spacing)

    if target_shape == vol.shape:
        return vol, target_spacing

    if SCIPY_AVAILABLE:
        matrix = np.diag([target_spacing[i] / spacing[i] for i in range(3)])
        offset = [
            (vol.shape[i] - 1) / 2.0
            - (target_shape[i] - 1) / 2.0 * target_spacing[i] / spacing[i]
            for i in range(3)
        ]
        resampled = ndi.affine_transform(
            vol, matrix, offset=offset, output_shape=target_shape,
            order=1, mode="nearest"
        )
    else:
        indices = []
        for i in range(3):
            positions = (np.arange(target_shape[i]) - (target_shape[i] - 1) / 2.0) \
                * target_spacing[i]
            index = positions / spacing[i] + (vol.shape[i] - 1) / 2.0
            indices.append(np.clip(np.round(index).astype(int), 0, vol.shape[i] - 1))
        resampled = vol[np.ix_(indices[0], indices[1], indices[2])]
    return np.asarray(resampled, dtype=np.float32), target_spacing

def resample_volume(volume, spacing, target_shape=None, target_spacing=None,
                    use_native=True):
    """体数据重采样统一入口；可替换为 C++ 原生加速实现。"""
    native = accelerator.get("resample_volume") if use_native else None
    if native is not None:
        return native(volume, spacing, target_shape=target_shape,
                      target_spacing=target_spacing)
    return _resample_volume_python(
        volume, spacing, target_shape=target_shape,
        target_spacing=target_spacing,
    )




