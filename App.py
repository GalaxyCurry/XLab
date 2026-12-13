# -*- coding: utf-8 -*-
"""医学影像仿真与分割工具（可运行版）。

在原有界面骨架的基础上补齐了可以真正跑通的算法流程：

    数字体模生成  ->  DRR 投影  ->  能谱仿真  ->  阈值/区域生长分割
    ->  Marching Cubes 三维重建（软件光栅化，鼠标可旋转）  ->  结果导出

运行环境（xlab 虚拟环境）：
    Python 3.11 + PySide6 + numpy + scipy + scikit-image
    + pydicom + nibabel + spekpy
缺任何一个可选库时，对应功能会在状态栏给出明确提示，而不会让程序崩溃。
"""

import glob
import json
import os
import sys

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QAction, QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDockWidget, QDoubleSpinBox, QFileDialog,
    QFrame, QGraphicsEllipseItem, QGraphicsLineItem, QGraphicsScene, QGraphicsSimpleTextItem,
    QGraphicsView, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QSlider, QSpinBox,
    QSplitter, QStatusBar, QTabWidget, QToolBar, QVBoxLayout, QWidget,
)

# ============================ 可选依赖检测 ============================
try:
    from scipy import ndimage as ndi
    SCIPY_AVAILABLE = True
except ImportError:  # pragma: no cover - 依赖缺失时仍可启动界面
    ndi = None
    SCIPY_AVAILABLE = False

try:
    from skimage import measure as skmeasure
    SKIMAGE_AVAILABLE = True
except ImportError:
    skmeasure = None
    SKIMAGE_AVAILABLE = False

try:
    import pydicom
    PYDICOM_AVAILABLE = True
except ImportError:
    pydicom = None
    PYDICOM_AVAILABLE = False

try:
    import nibabel as nib
    NIBABEL_AVAILABLE = True
except ImportError:
    nib = None
    NIBABEL_AVAILABLE = False

try:
    import spekpy
    SPEKPY_AVAILABLE = True
except ImportError:
    spekpy = None
    SPEKPY_AVAILABLE = False

try:
    # 仅使用 VTK 核心 + 离屏渲染，避免依赖 vtkmodules.qt（不同 VTK 版本差异很大）
    import vtk
    from vtkmodules.util.numpy_support import (
        numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy,
    )
    VTK_AVAILABLE = True
except Exception:
    vtk = None
    VTK_AVAILABLE = False


# ============================ 常量 ============================
HU_AIR = -1000.0
HU_LUNG = -800.0
HU_CSF = 10.0
HU_SOFT = 40.0
HU_BONE = 1000.0

# 三维 Shepp-Logan 椭球参数：(幅值, a, b, c, x0, y0, z0, 绕 z 轴旋转角)
_SHEPP_LOGAN_3D = (
    (1.00, 0.6900, 0.9200, 0.9000, 0.0000, 0.0000, 0.0000, 0.0),
    (-0.80, 0.6624, 0.8740, 0.8800, 0.0000, -0.0184, 0.0000, 0.0),
    (-0.20, 0.1100, 0.3100, 0.2200, 0.2200, 0.0000, 0.0000, -18.0),
    (-0.20, 0.1600, 0.4100, 0.2800, -0.2200, 0.0000, 0.0000, 18.0),
    (0.10, 0.2100, 0.2500, 0.4100, 0.0000, 0.3500, -0.1500, 0.0),
    (0.10, 0.0460, 0.0460, 0.0500, 0.0000, 0.1000, 0.2500, 0.0),
    (0.10, 0.0460, 0.0460, 0.0500, 0.0000, -0.1000, 0.2500, 0.0),
    (0.10, 0.0460, 0.0230, 0.0500, -0.0800, -0.6050, 0.0000, 0.0),
    (0.10, 0.0230, 0.0230, 0.0200, 0.0000, -0.6060, 0.0000, 0.0),
    (0.10, 0.0230, 0.0460, 0.0200, 0.0600, -0.6050, 0.0000, 0.0),
)


# ============================ 通用数值工具 ============================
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
    """按旋转矩阵重采样一张任意平面。"""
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
              - coords[:, None] * row_axis[0])
    grid_y = (center[1]
              + coords[None, :] * col_axis[1]
              - coords[:, None] * row_axis[1])
    grid_z = (center[2]
              + coords[None, :] * col_axis[2]
              - coords[:, None] * row_axis[2])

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


def resample_volume(volume, spacing, target_shape=None, target_spacing=None):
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


# ============================ 数字体模 ============================
def build_shepp_logan_volume(shape=(128, 128, 128), fov_mm=200.0):
    """生成三维 Shepp-Logan 体模并映射为 CT 值（HU）。"""
    nz, ny, nx = shape
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, nz),
        np.linspace(-1.0, 1.0, ny),
        np.linspace(-1.0, 1.0, nx),
        indexing="ij",
    )

    total = np.zeros(shape, dtype=np.float32)
    for amp, a, b, c, x0, y0, z0, alpha in _SHEPP_LOGAN_3D:
        ca = np.cos(np.deg2rad(alpha))
        sa = np.sin(np.deg2rad(alpha))
        xr = ca * (xx - x0) + sa * (yy - y0)
        yr = -sa * (xx - x0) + ca * (yy - y0)
        inside = ((xr / a) ** 2 + (yr / b) ** 2 + ((zz - z0) / c) ** 2) <= 1.0
        total += amp * inside.astype(np.float32)

    _, a, b, c, _, _, _, _ = _SHEPP_LOGAN_3D[0]
    head = ((xx / a) ** 2 + (yy / b) ** 2 + (zz / c) ** 2) <= 1.0

    hu = np.full(shape, HU_AIR, dtype=np.float32)
    hu[head] = HU_SOFT                 # 脑组织 / 软组织
    hu[head & (total < 0.06)] = HU_CSF  # 脑室
    hu[head & (total >= 0.55)] = HU_BONE  # 颅骨
    spacing = (fov_mm / nz, fov_mm / ny, fov_mm / nx)
    return hu, spacing


def build_demo_volume(kind="shepp", shape=(128, 128, 128), fov_mm=200.0,
                      diameter_mm=160.0):
    """根据界面选择的模体类型生成 CT 体数据。"""
    if "Shepp" in kind:
        return build_shepp_logan_volume(shape, fov_mm)

    nz, ny, nx = shape
    zz, yy, xx = np.meshgrid(
        np.linspace(-fov_mm / 2.0, fov_mm / 2.0, nz),
        np.linspace(-fov_mm / 2.0, fov_mm / 2.0, ny),
        np.linspace(-fov_mm / 2.0, fov_mm / 2.0, nx),
        indexing="ij",
    )
    radius = np.hypot(xx, yy)
    body = radius <= diameter_mm / 2.0
    hu = np.full(shape, HU_AIR, dtype=np.float32)

    if "骨盆" in kind:
        hu[body] = HU_SOFT
        # 两侧髂骨：大椭球
        for cx in (-0.28, 0.28):
            bone = (((xx - cx * diameter_mm) / (0.24 * diameter_mm)) ** 2
                    + (yy / (0.20 * diameter_mm)) ** 2
                    + (zz / (0.30 * fov_mm)) ** 2) <= 1.0
            hu[bone] = HU_BONE
        # 股骨头 + 股骨颈
        for cx in (-0.18, 0.18):
            head = (((xx - cx * diameter_mm) / (0.10 * diameter_mm)) ** 2
                    + ((yy + 0.15 * diameter_mm) / (0.10 * diameter_mm)) ** 2
                    + ((zz - 0.25 * fov_mm) / (0.12 * fov_mm)) ** 2) <= 1.0
            hu[head] = HU_BONE * 0.9
        # 骶骨
        sacrum = ((xx / (0.08 * diameter_mm)) ** 2
                  + (yy / (0.10 * diameter_mm)) ** 2
                  + ((zz + 0.10 * fov_mm) / (0.18 * fov_mm)) ** 2) <= 1.0
        hu[sacrum] = HU_BONE * 0.85
    elif "Catphan" in kind:
        hu[body] = 0.0  # 水等效
        # 6 个不同密度的插入柱
        for i, value in enumerate((-800, -200, 0, 100, 400, 900)):
            ang = 2.0 * np.pi * i / 6.0
            cx = 0.28 * diameter_mm * np.cos(ang)
            cy = 0.28 * diameter_mm * np.sin(ang)
            insert = (((xx - cx) / (0.07 * diameter_mm)) ** 2
                      + ((yy - cy) / (0.07 * diameter_mm)) ** 2
                      + (zz / (0.25 * fov_mm)) ** 2) <= 1.0
            hu[body & insert] = value
        # 中心线对模块
        pairs = (((xx / (0.10 * diameter_mm)) ** 2
                  + ((yy - 0.020 * diameter_mm) / (0.0025 * diameter_mm)) ** 2
                  + (zz / (0.25 * fov_mm)) ** 2) <= 1.0)
        hu[body & pairs] = HU_BONE
    elif "均匀" in kind:
        hu[body] = 0.0
        rod = (radius <= 0.07 * diameter_mm) & (np.abs(zz) <= 0.35 * fov_mm)
        hu[body & rod] = 800.0
    else:
        hu[body] = 0.0
        core = (radius <= 0.08 * diameter_mm) & (np.abs(zz) <= 0.25 * fov_mm)
        hu[body & core] = HU_BONE

    spacing = (fov_mm / nz, fov_mm / ny, fov_mm / nx)
    return hu, spacing


# ============================ 数据导入 ============================
def load_dicom_series(folder):
    """读取 DICOM 序列并重建成 (z, y, x) 的 HU 体数据。"""
    if not PYDICOM_AVAILABLE:
        raise RuntimeError("未安装 pydicom，无法读取 DICOM（pip install pydicom）")

    slices = []
    for path in sorted(glob.glob(os.path.join(folder, "**", "*"), recursive=True)):
        if not os.path.isfile(path):
            continue
        try:
            ds = pydicom.dcmread(path, force=True)
        except Exception:
            continue
        if not hasattr(ds, "PixelData"):
            continue
        slices.append(ds)
    if not slices:
        raise RuntimeError("该文件夹中未找到可读取的 DICOM 图像")

    def _position(ds):
        ipp = getattr(ds, "ImagePositionPatient", None)
        if ipp is not None and len(ipp) >= 3:
            return float(ipp[2])
        return float(getattr(ds, "InstanceNumber", 0))

    slices.sort(key=_position)

    volume = []
    for ds in slices:
        pixels = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        volume.append(pixels * slope + intercept)
    volume = np.stack(volume).astype(np.float32)

    pixel_spacing = getattr(slices[0], "PixelSpacing", [1.0, 1.0])
    dy, dx = float(pixel_spacing[0]), float(pixel_spacing[1])
    if len(slices) > 1:
        z_positions = sorted(_position(ds) for ds in slices)
        differences = np.diff(z_positions)
        differences = differences[differences > 1e-6]
        dz = float(np.median(differences)) if differences.size else 1.0
    else:
        dz = float(getattr(slices[0], "SliceThickness", 1.0) or 1.0)
    return volume, (dz, dy, dx)


def load_nifti_file(path):
    """读取 NIfTI 并转成 (z, y, x) 体数据。"""
    if not NIBABEL_AVAILABLE:
        raise RuntimeError("未安装 nibabel，无法读取 NIfTI（pip install nibabel）")
    image = nib.load(path)
    data = np.asarray(image.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    # nibabel 采用 (x, y, z)，这里转置为 (z, y, x)
    volume = np.ascontiguousarray(np.transpose(data, (2, 1, 0)))
    zooms = image.header.get_zooms()
    spacing = (float(zooms[2]), float(zooms[1]), float(zooms[0]))
    return volume, spacing



# ============================ DRR 投影 ============================
def hu_to_mu(hu, energy_kev=60.0):
    """把 HU 映射为线性衰减系数（1/mm）的简化两物质模型。"""
    energy = max(float(energy_kev), 20.0)
    mu_water = 0.0206 * (60.0 / energy) ** 2.7
    density = np.clip(1.0 + np.asarray(hu, dtype=np.float32) / 1000.0, 0.0, 4.0)
    return density * mu_water


def drr_project(volume, spacing, angle_deg=0.0, energy_kev=60.0, ssd_mm=1000.0,
                sid_mm=1500.0, out_size=512, noise=0.0,
                out_width=None, out_height=None, detector_pixel_mm=None,
                offset_x_mm=0.0, offset_y_mm=0.0):
    """平行束 DRR 投影，支持自定义输出分辨率、探测器像素间距与偏移。

    返回 (线积分图像, (spacing_x, spacing_y))：数值越大表示射线穿过的衰减物质
    越多（骨为亮），与常规 DRR / X 光片的显示习惯一致；spacing 为探测器像素间距（mm）。

    探测器采样规则：
      - detector_pixel_mm 为空时，整幅投影铺满输出，像素间距由视场/分辨率反推；
      - 给出 detector_pixel_mm 时，按该间距在探测器平面上采样，并按 SID/SSD 放大；
      - offset_x_mm / offset_y_mm 表示探测器中心相对中心射线的偏移（mm）。

    体数据方向约定为 (z, y, x)：z 为头脚方向，x 为左右方向，y 为前后方向。
    机架绕 z 轴旋转 angle_deg，沿 y 方向积分得到 (z, x) 的投影图。
    """
    vol = np.asarray(volume, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError("DRR 需要三维体数据")
    dz, dy, dx = (float(v) for v in spacing)

    mu = hu_to_mu(vol, energy_kev)
    if abs(angle_deg) > 1e-6:
        if not SCIPY_AVAILABLE:
            raise RuntimeError("旋转投影需要 scipy（pip install scipy）")
        mu = ndi.rotate(mu, float(angle_deg), axes=(1, 2), reshape=False,
                        order=1, mode="constant", cval=0.0)

    integral = mu.sum(axis=1) * dy  # 沿射线方向的衰减积分 ∫μ dl
    nz, nx = integral.shape

    width = int(out_width or out_size)
    height = int(out_height or out_size)
    width = max(width, 2)
    height = max(height, 2)
    magnification = max(float(sid_mm), 1.0) / max(float(ssd_mm), 1.0)

    if detector_pixel_mm is None:
        # 自动：按统一像素尺寸铺满输出（保持方形像素，必要时留黑边）
        span_x = max(nx - 1, 1) * dx
        span_z = max(nz - 1, 1) * dz
        pixel = max(span_x / max(width - 1, 1),
                    span_z / max(height - 1, 1))
        shift_x = float(offset_x_mm) / magnification
        shift_y = float(offset_y_mm) / magnification
        col_mm = (np.arange(width) - (width - 1) / 2.0) * pixel + shift_x
        row_mm = (np.arange(height) - (height - 1) / 2.0) * pixel + shift_y
        spacing_x = pixel * magnification
        spacing_y = pixel * magnification
    else:
        # 指定探测器像素间距与偏移，按几何放大折算到等中心平面采样
        if isinstance(detector_pixel_mm, (tuple, list)):
            pixel_x, pixel_y = float(detector_pixel_mm[0]), float(detector_pixel_mm[1])
        else:
            pixel_x = pixel_y = float(detector_pixel_mm)
        if pixel_x <= 0 or pixel_y <= 0:
            raise ValueError("探测器像素间距必须大于 0")
        cols = (np.arange(width) - (width - 1) / 2.0) * pixel_x
        rows = (np.arange(height) - (height - 1) / 2.0) * pixel_y
        col_mm = (cols + float(offset_x_mm)) / magnification
        row_mm = (rows + float(offset_y_mm)) / magnification
        spacing_x = pixel_x
        spacing_y = pixel_y

    col_index = col_mm / dx + (nx - 1) / 2.0
    row_index = row_mm / dz + (nz - 1) / 2.0

    if SCIPY_AVAILABLE:
        grid_row, grid_col = np.meshgrid(row_index, col_index, indexing="ij")
        image = ndi.map_coordinates(integral, [grid_row, grid_col],
                                    order=1, mode="constant", cval=0.0)
    else:
        rows = np.clip(np.round(row_index).astype(int), 0, nz - 1)
        cols = np.clip(np.round(col_index).astype(int), 0, nx - 1)
        image = integral[np.ix_(rows, cols)]

    if noise > 0.0:
        # 在探测器信号域加入泊松噪声，再取对数回到线积分
        rng = np.random.default_rng(2024)
        signal = rng.poisson(np.exp(-np.clip(image, 0.0, 60.0)) * 1e5) / 1e5
        image = -np.log(np.clip(signal, 1e-9, None))

    return (np.asarray(image, dtype=np.float32),
            (float(spacing_x), float(spacing_y)))


_FILTERS = {
    "无滤过": [],
    "铝滤过 1mm": [("Al", 1.0)],
    "铜滤过 0.5mm": [("Cu", 0.5)],
    "铝+铜复合滤过": [("Al", 1.0), ("Cu", 0.5)],
}


def _analytic_spectrum(kvp=80.0, filter_name="无滤过", n=240):
    """spekpy 不可用时的解析近似能谱（Kramers + 指数滤过）。"""
    e0 = float(kvp)
    energy = np.linspace(5.0, e0, n)
    counts = np.clip(e0 - energy, 0.0, None) * (energy / max(e0, 1.0))
    mu_al = 0.135 * (60.0 / np.maximum(energy, 1.0)) ** 2.7
    mu_cu = 5.0 * mu_al
    thickness_al, thickness_cu = 2.5, 0.0  # 管壳固有滤过
    for material, thickness in _FILTERS.get(filter_name, []):
        if material == "Al":
            thickness_al += thickness
        elif material == "Cu":
            thickness_cu += thickness
    counts = counts * np.exp(-(mu_al * thickness_al + mu_cu * thickness_cu))
    return energy.astype(np.float32), counts.astype(np.float32)


def spectrum_curve(kvp=80.0, filter_name="无滤过"):
    """返回 (能量 keV 数组, 光子数数组)。优先使用 spekpy。

    任何球管都有约 2.5 mm Al 的固有滤过，界面上选择的附加滤过在此基础上叠加。
    """
    if SPEKPY_AVAILABLE:
        try:
            spek = spekpy.Spek(kvp=float(kvp), mas=10.0)
            spek.filter("Al", 2.5)  # 管壳固有滤过
            for material, thickness in _FILTERS.get(filter_name, []):
                spek.filter(material, float(thickness))
            energy, counts = spek.get_spectrum()
            energy = np.asarray(energy, dtype=np.float32)
            counts = np.asarray(counts, dtype=np.float32)
            if energy.size > 1:
                return energy, counts
        except Exception:
            pass
    return _analytic_spectrum(kvp, filter_name)


def spectrum_statistics(energy, counts):
    """计算平均能量等描述量。"""
    energy = np.asarray(energy, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    total = float(counts.sum())
    if total <= 0:
        return {"mean_kev": 0.0, "fluence": 0.0}
    return {
        "mean_kev": float((energy * counts).sum() / total),
        "fluence": total,
    }



def spectral_drr(volume, spacing, angle_deg, kvp, filter_name,
                 ssd_mm, sid_mm, out_width, out_height,
                 detector_pixel_mm=None, offset_x_mm=0.0, offset_y_mm=0.0):
    """按能谱分带加权，模拟多能（束硬化）DRR。

    返回 (线积分图像, (spacing_x, spacing_y))。
    """
    energy, counts = spectrum_curve(kvp, filter_name)
    counts = np.asarray(counts, dtype=np.float64)
    if counts.size != energy.size or counts.sum() <= 0:
        counts = np.ones_like(energy, dtype=np.float64)
    weights = counts / counts.sum()
    cdf = np.cumsum(weights)

    bands = ((0.0, 0.25), (0.25, 0.75), (0.75, 1.0))
    signal = np.zeros((int(out_height), int(out_width)), dtype=np.float32)
    total_weight = 0.0
    pixel_spacing = None
    for lo, hi in bands:
        mask = (cdf > lo) & (cdf <= hi)
        if not np.any(mask):
            continue
        band_weight = float(weights[mask].sum())
        if band_weight <= 0:
            continue
        effective = float((np.asarray(energy)[mask] * weights[mask]).sum() / band_weight)
        band_integral, spacing_band = drr_project(
            volume, spacing, angle_deg=angle_deg, energy_kev=effective,
            ssd_mm=ssd_mm, sid_mm=sid_mm,
            out_width=out_width, out_height=out_height,
            detector_pixel_mm=detector_pixel_mm,
            offset_x_mm=offset_x_mm, offset_y_mm=offset_y_mm,
        )
        pixel_spacing = spacing_band
        # 先在探测器信号域按能谱权重叠加，再取负对数回到线积分，
        # 这样低能成分先被骨衰减，能自然体现束硬化效应
        signal += band_weight * np.exp(-np.clip(band_integral, 0.0, 60.0))
        total_weight += band_weight

    if total_weight <= 0:
        effective = float(kvp) * 0.6
        image, pixel_spacing = drr_project(
            volume, spacing, angle_deg=angle_deg, energy_kev=effective,
            ssd_mm=ssd_mm, sid_mm=sid_mm,
            out_width=out_width, out_height=out_height,
            detector_pixel_mm=detector_pixel_mm,
            offset_x_mm=offset_x_mm, offset_y_mm=offset_y_mm,
        )
        return image, pixel_spacing

    signal /= total_weight
    image = -np.log(np.clip(signal, 1e-12, None)).astype(np.float32)
    return image, pixel_spacing


# ============================ 分割算法 ============================
def otsu_threshold(image, bins=256, sample_mask=None):
    """一维 Otsu 阈值（numpy 实现），可只在指定区域内统计。"""
    arr = np.asarray(image, dtype=np.float32)
    values = arr.ravel()
    if sample_mask is not None:
        candidate = arr[np.asarray(sample_mask, dtype=bool)]
        if candidate.size > 0:
            values = candidate
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-9:
        return lo

    hist, edges = np.histogram(values, bins=bins, range=(lo, hi))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return lo
    centers = (edges[:-1] + edges[1:]) / 2.0
    weight_bg = np.cumsum(hist)
    weight_fg = total - weight_bg
    sum_bg = np.cumsum(hist * centers)
    sum_total = sum_bg[-1]
    valid = (weight_bg > 0) & (weight_fg > 0)
    mean_bg = np.divide(sum_bg, weight_bg, out=np.zeros_like(sum_bg), where=weight_bg > 0)
    mean_fg = np.divide(sum_total - sum_bg, weight_fg,
                        out=np.zeros_like(sum_bg), where=weight_fg > 0)
    variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
    variance[~valid] = -1.0
    index = int(np.argmax(variance))
    return float(centers[index])


def region_grow_mask(image, seed=None, tolerance=None):
    """区域生长：从种子点开始按灰度容差扩展。"""
    arr = np.asarray(image, dtype=np.float32)
    if seed is None:
        seed = np.unravel_index(int(np.argmax(arr)), arr.shape)
    if tolerance is None:
        tolerance = 0.15 * (float(arr.max()) - float(arr.min()))
    if SKIMAGE_AVAILABLE:
        from skimage.segmentation import flood
        mask = flood(arr, tuple(int(v) for v in seed), tolerance=float(tolerance))
    else:
        mask = np.abs(arr - arr[tuple(seed)]) <= tolerance
    return mask


def refine_mask(mask, min_size=32, fill_holes=True):
    """形态学后处理：闭运算 + 谨慎开运算 + 可选填洞 + 去除小连通域。

    骨壳往往只有 1-2 个体素厚，因此使用全连接结构元素；
    若开运算会抹掉一半以上的结果（薄壁结构），则自动跳过开运算。
    三维颅骨是闭合薄壳，填洞会把颅内组织一起填成骨，故三维路径需关闭填洞。
    """
    m = np.asarray(mask, dtype=bool)
    if m.size == 0 or not SCIPY_AVAILABLE:
        return m
    structure = ndi.generate_binary_structure(m.ndim, m.ndim)
    m = ndi.binary_closing(m, structure, iterations=1)
    opened = ndi.binary_opening(m, structure, iterations=1)
    if opened.sum() >= 0.5 * max(int(m.sum()), 1):
        m = opened
    if fill_holes:
        m = ndi.binary_fill_holes(m)
    labels, count = ndi.label(m)
    if count > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        keep = np.where(sizes >= int(min_size))[0]
        m = np.isin(labels, keep)
    return m



# ============================ 三维重建与几何导出 ============================
def _block_max_pool(mask, step):
    """按 step 做块内最大池化，降采样时保留薄骨壳。"""
    mask = np.asarray(mask, dtype=bool)
    nz, ny, nx = mask.shape
    pad = ((-nz) % step, (-ny) % step, (-nx) % step)
    if any(pad):
        mask = np.pad(mask, ((0, pad[0]), (0, pad[1]), (0, pad[2])),
                      mode="constant", constant_values=False)
    nz, ny, nx = mask.shape
    blocks = mask.reshape(nz // step, step, ny // step, step, nx // step, step)
    return blocks.any(axis=(1, 3, 5))


def marching_cubes_mesh(volume, spacing, iso, max_dim=128, smooth=False):
    """对 HU 体数据提取等值面。

    降采样时使用块内最大池化而不是抽样，保证 1-2 体素厚的骨壳不会被打断。
    """
    if not SKIMAGE_AVAILABLE:
        raise RuntimeError("三维重建需要 scikit-image（pip install scikit-image）")
    vol = np.asarray(volume, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError("三维重建需要三维体数据")

    step = max(1, int(np.ceil(max(vol.shape) / float(max_dim))))
    mask = vol >= float(iso)
    used_spacing = tuple(float(s) * step for s in spacing)
    if step > 1:
        mask = _block_max_pool(mask, step)

    if not mask.any():
        raise RuntimeError("当前阈值下没有可重建的体素，请降低骨阈值")

    if smooth and SCIPY_AVAILABLE:
        # 先轻微膨胀让 1-2 体素厚的骨壳闭合，再用有符号距离场 + 高斯平滑
        # 提取零等值面；这样既闭合光滑，又不会把薄骨壳整体溶掉
        mask = ndi.binary_dilation(mask, iterations=1)
        inside = ndi.distance_transform_edt(mask)
        outside = ndi.distance_transform_edt(~mask)
        field = ndi.gaussian_filter((inside - outside).astype(np.float32), sigma=1.0)
        verts, faces, _, _ = skmeasure.marching_cubes(
            field, level=0.0, spacing=used_spacing
        )
    else:
        verts, faces, _, _ = skmeasure.marching_cubes(
            mask.astype(np.float32), level=0.5, spacing=used_spacing
        )
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)

    # 去掉退化三角形（重合顶点/零面积），否则法线计算会出现局部“麻点”
    valid = ((faces[:, 0] != faces[:, 1])
             & (faces[:, 1] != faces[:, 2])
             & (faces[:, 0] != faces[:, 2]))
    faces = faces[valid]
    triangles = verts[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1)
    faces = faces[areas > 1e-9]
    if len(faces) == 0:
        raise RuntimeError("等值面提取失败，请调整阈值后重试")

    # 统一为外向法线（逆时针绕序），渲染时才能做背面剔除
    triangles = verts[faces]
    signed_volume = np.einsum(
        "ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])
    ).sum()
    if signed_volume < 0:
        faces = faces[:, [0, 2, 1]]

    triangles = verts[faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0],
                            triangles[:, 2] - triangles[:, 0])
    normals = np.zeros_like(verts)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths == 0] = 1.0
    normals /= lengths[:, None]
    return verts, faces, normals.astype(np.float32)


def write_binary_stl(path, verts, faces):
    """把三角网格写成二进制 STL（毫米单位）。"""
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    triangles = verts[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0],
                       triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths == 0] = 1.0
    normals = normals / lengths[:, None]

    record = np.zeros(len(faces), dtype=[
        ("normal", "<f4", (3,)),
        ("vertices", "<f4", (3, 3)),
        ("attr", "<u2"),
    ])
    record["normal"] = normals
    record["vertices"] = triangles
    record["attr"] = 0

    with open(path, "wb") as handle:
        handle.write(b"XLab binary STL".ljust(80, b" "))
        handle.write(np.uint32(len(faces)).tobytes())
        handle.write(record.tobytes())


def save_dicom_image(path, array):
    """把二维图像保存为 DICOM 二次采集（Secondary Capture）。"""
    if not PYDICOM_AVAILABLE:
        raise RuntimeError("未安装 pydicom，无法导出 DICOM（pip install pydicom）")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

    data = np.ascontiguousarray(normalize_to_u8(array))
    height, width = data.shape

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    dataset = FileDataset(path, {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = SecondaryCaptureImageStorage
    dataset.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    dataset.PatientName = "XLab^Demo"
    dataset.PatientID = "XLAB"
    dataset.Modality = "OT"
    dataset.SeriesNumber = 1
    dataset.InstanceNumber = 1
    dataset.Rows = height
    dataset.Columns = width
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 8
    dataset.BitsStored = 8
    dataset.HighBit = 7
    dataset.PixelRepresentation = 0
    dataset.PixelData = data.tobytes()
    dataset.save_as(path, write_like_original=False)


def save_nifti_file(path, volume, spacing):
    """把 (z, y, x) 体数据按 NIfTI 约定写回 (x, y, z)。"""
    if not NIBABEL_AVAILABLE:
        raise RuntimeError("未安装 nibabel，无法导出 NIfTI（pip install nibabel）")
    data = np.ascontiguousarray(np.transpose(np.asarray(volume, dtype=np.float32),
                                             (2, 1, 0)))
    affine = np.diag([spacing[2], spacing[1], spacing[0], 1.0])
    image = nib.Nifti1Image(data, affine)
    image.header.set_zooms((float(spacing[2]), float(spacing[1]), float(spacing[0])))
    nib.save(image, path)


def render_mesh_image(verts, faces, normals, width=800, height=800,
                      azimuth_deg=30.0, elevation_deg=15.0, zoom=1.0,
                      background=(12, 16, 22), antialias=True):
    """正交投影 + 背面剔除 + 画家算法的软件三维渲染，返回 QImage。"""
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    normals = np.asarray(normals, dtype=np.float32)

    azimuth = np.deg2rad(float(azimuth_deg))
    elevation = np.deg2rad(float(elevation_deg))
    rot_z = np.array([[np.cos(azimuth), -np.sin(azimuth), 0.0],
                      [np.sin(azimuth), np.cos(azimuth), 0.0],
                      [0.0, 0.0, 1.0]], dtype=np.float32)
    rot_x = np.array([[1.0, 0.0, 0.0],
                      [0.0, np.cos(elevation), -np.sin(elevation)],
                      [0.0, np.sin(elevation), np.cos(elevation)]], dtype=np.float32)
    rotation = rot_x @ rot_z

    points = verts @ rotation.T

    center = (points.min(axis=0) + points.max(axis=0)) / 2.0
    points = points - center
    extent = max(float(np.ptp(points[:, 0])), float(np.ptp(points[:, 1])), 1e-6)
    scale = 0.92 * min(width, height) / extent * float(zoom)

    screen_x = width / 2.0 + points[:, 0] * scale
    screen_y = height / 2.0 - points[:, 1] * scale
    depth = points[:, 2]

    triangles = points[faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0],
                            triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(face_normals, axis=1)
    lengths[lengths == 0] = 1.0
    face_normals = face_normals / lengths[:, None]

    light = np.array([0.35, 0.45, 0.82], dtype=np.float32)
    light /= np.linalg.norm(light)
    intensity = 0.18 + 0.82 * np.abs(face_normals @ light)
    intensity = np.clip(intensity, 0.0, 1.0)

    face_depth = depth[faces].mean(axis=1)
    facing = face_normals[:, 2]
    if float(np.mean(facing > 0.0)) < 0.35:
        facing = -facing  # 整体绕序相反时翻转判断
    visible = np.where(facing > 0.0)[0]
    if visible.size == 0:
        visible = np.arange(len(faces))
    order = visible[np.argsort(face_depth[visible])]

    image = QImage(int(width), int(height), QImage.Format.Format_RGB32)
    image.fill(QColor(*background))
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, bool(antialias))
        painter.setPen(Qt.PenStyle.NoPen)
        base = np.array([232, 222, 202], dtype=np.float32)
        for index in order:
            face = faces[index]
            shade = intensity[index]
            color = base * shade
            painter.setBrush(QColor(int(color[0]), int(color[1]), int(color[2])))
            painter.drawPolygon(QPolygonF([
                QPointF(float(screen_x[face[0]]), float(screen_y[face[0]])),
                QPointF(float(screen_x[face[1]]), float(screen_y[face[1]])),
                QPointF(float(screen_x[face[2]]), float(screen_y[face[2]])),
            ]))
    finally:
        painter.end()
    return image



def draw_axes_triad(painter, width, height, azimuth_deg=30.0, elevation_deg=15.0,
                    length=18.0):
    """在绘制设备左下角画 X/Y/Z 三轴指示器（随视图朝向旋转，尺寸紧凑）。"""
    azimuth = np.deg2rad(float(azimuth_deg))
    elevation = np.deg2rad(float(elevation_deg))
    rot_z = np.array([[np.cos(azimuth), -np.sin(azimuth), 0.0],
                      [np.sin(azimuth), np.cos(azimuth), 0.0],
                      [0.0, 0.0, 1.0]])
    rot_x = np.array([[1.0, 0.0, 0.0],
                      [0.0, np.cos(elevation), -np.sin(elevation)],
                      [0.0, np.sin(elevation), np.cos(elevation)]])
    rotation = rot_x @ rot_z

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    box = QRectF(5.0, height - 2.0 * length - 20.0,
                 2.0 * length + 14.0, 2.0 * length + 16.0)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(8, 10, 14, 120))
    painter.drawRoundedRect(box, 5.0, 5.0)

    font = painter.font()
    font.setPointSize(7)
    painter.setFont(font)

    origin = QPointF(box.left() + length + 6.0, box.bottom() - length - 3.0)
    axes = (
        (np.array([1.0, 0.0, 0.0]), QColor(235, 96, 96), "X"),
        (np.array([0.0, 1.0, 0.0]), QColor(104, 205, 128), "Y"),
        (np.array([0.0, 0.0, 1.0]), QColor(104, 164, 244), "Z"),
    )
    for axis, color, name in axes:
        vector = rotation @ axis
        end = QPointF(origin.x() + vector[0] * length,
                      origin.y() - vector[1] * length)
        painter.setPen(QPen(color, 1.6))
        painter.drawLine(origin, end)
        painter.setBrush(color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(end, 1.8, 1.8)
        painter.setPen(color)
        painter.drawText(
            QPointF(end.x() + (2.0 if vector[0] >= 0 else -8.0),
                    end.y() + (-3.0 if vector[1] >= 0 else 9.0)),
            name,
        )
    painter.restore()


class VtkMeshRenderer:
    """基于 VTK 离屏渲染的三维网格渲染器（z-buffer + Phong 光照）。"""

    def __init__(self, background=(12, 16, 22)):
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(*(channel / 255.0 for channel in background))
        self.render_window = vtk.vtkRenderWindow()
        self.render_window.SetOffScreenRendering(1)
        self.render_window.AddRenderer(self.renderer)
        self.actor = None
        self.center = np.zeros(3, dtype=np.float64)
        self.radius = 1.0

    def set_mesh(self, verts, faces, normals):
        verts = np.ascontiguousarray(verts, dtype=np.float32)
        faces = np.ascontiguousarray(faces, dtype=np.int64)

        points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(verts, deep=True))

        ids = np.empty((len(faces), 4), dtype=np.int64)
        ids[:, 0] = 3
        ids[:, 1:] = faces
        cells = vtk.vtkCellArray()
        cells.SetCells(len(faces), numpy_to_vtkIdTypeArray(ids.ravel(), deep=True))

        polydata = vtk.vtkPolyData()
        polydata.SetPoints(points)
        polydata.SetPolys(cells)
        if normals is not None and len(normals) == len(verts):
            vtk_normals = numpy_to_vtk(
                np.ascontiguousarray(normals, dtype=np.float32), deep=True
            )
            vtk_normals.SetName("Normals")
            polydata.GetPointData().SetNormals(vtk_normals)

        mapper = vtk.vtkPolyDataMapper()
        mapper.ScalarVisibilityOff()

        # 用 vtkPolyDataNormals 统一法线方向，避免自算法线局部不一致产生“麻点”
        normals_filter = vtk.vtkPolyDataNormals()
        normals_filter.SetInputData(polydata)
        normals_filter.ConsistencyOn()
        normals_filter.AutoOrientNormalsOn()
        normals_filter.SplittingOff()
        normals_filter.Update()
        surface = normals_filter.GetOutput()
        mapper.SetInputData(surface)

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(0.91, 0.87, 0.79)
        prop.SetInterpolationToPhong()
        prop.SetAmbient(0.18)
        prop.SetDiffuse(0.82)
        prop.SetSpecular(0.18)
        prop.SetSpecularPower(24.0)

        self.renderer.RemoveAllViewProps()
        self.renderer.AddActor(actor)
        self.actor = actor

        bounds = np.asarray(surface.GetBounds(), dtype=np.float64)
        self.center = np.array([
            (bounds[0] + bounds[1]) / 2.0,
            (bounds[2] + bounds[3]) / 2.0,
            (bounds[4] + bounds[5]) / 2.0,
        ])
        self.radius = max(bounds[1] - bounds[0], bounds[3] - bounds[2],
                          bounds[5] - bounds[4]) / 2.0
        if self.radius <= 0:
            self.radius = 1.0

    def clear(self):
        self.renderer.RemoveAllViewProps()
        self.actor = None

    def render(self, width, height, azimuth_deg, elevation_deg, zoom=1.0):
        width = max(64, int(width))
        height = max(64, int(height))
        self.render_window.SetSize(width, height)

        camera = self.renderer.GetActiveCamera()
        camera.ParallelProjectionOn()
        camera.SetViewUp(0.0, 0.0, 1.0)

        azimuth = np.deg2rad(float(azimuth_deg))
        elevation = np.deg2rad(float(np.clip(elevation_deg, -85.0, 85.0)))
        distance = self.radius * 3.0
        position = self.center + distance * np.array([
            np.cos(elevation) * np.sin(azimuth),
            -np.cos(elevation) * np.cos(azimuth),
            np.sin(elevation),
        ])
        camera.SetPosition(*position)
        camera.SetFocalPoint(*self.center)
        camera.SetParallelScale(self.radius * 1.05 / max(float(zoom), 0.05))

        self.render_window.Render()

        window_to_image = vtk.vtkWindowToImageFilter()
        window_to_image.SetInput(self.render_window)
        window_to_image.SetScale(1)
        window_to_image.ReadFrontBufferOff()
        window_to_image.Update()
        rendered = window_to_image.GetOutput()
        scalars = rendered.GetPointData().GetScalars()
        if scalars is None:
            raise RuntimeError("VTK 离屏渲染没有输出图像")
        dims = rendered.GetDimensions()
        array = vtk_to_numpy(scalars).reshape(dims[1], dims[0], -1)[::-1]
        rgb = np.ascontiguousarray(array[:, :, :3]).astype(np.int16)
        # 轻微抖动，打散 8 位色的渐变条纹
        bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6],
                          [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.int16)
        height, width = rgb.shape[:2]
        pattern = np.tile(bayer, (height // 4 + 1, width // 4 + 1))[:height, :width]
        rgb = np.clip(rgb + ((pattern - 8) // 6)[:, :, None], 0, 255).astype(np.uint8)
        return QImage(rgb.data, dims[0], dims[1], 3 * dims[0],
                      QImage.Format.Format_RGB888).copy()


class CArmRenderer:
    """C 臂几何三维示意图渲染器（VTK 离屏渲染）。"""

    def __init__(self):
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.10, 0.12, 0.15)
        self.window = vtk.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.AddRenderer(self.renderer)
        self.detector_gray = None
        self.anatomy_polydata = None

    def _add_polydata(self, polydata, color, opacity=1.0, specular=0.15):
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(polydata)
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*color)
        prop.SetOpacity(float(opacity))
        prop.SetInterpolationToPhong()
        prop.SetAmbient(0.25)
        prop.SetDiffuse(0.75)
        prop.SetSpecular(float(specular))
        prop.SetSpecularPower(24.0)
        self.renderer.AddActor(actor)
        return actor

    def _add_source(self, source, color, opacity=1.0, specular=0.15):
        source.Update()
        return self._add_polydata(source.GetOutput(), color, opacity, specular)

    def set_detector_image(self, array):
        """设置探测器上显示的 DRR / X 光图像（自动做局部对比度增强）。"""
        if array is None:
            self.detector_gray = None
            return
        data = np.asarray(array, dtype=np.float32)
        gray = normalize_to_u8(data)
        if SKIMAGE_AVAILABLE:
            try:
                from skimage import exposure
                enhanced = exposure.equalize_adapthist(gray, clip_limit=0.01)
                gray = np.clip(enhanced * 255.0, 0, 255).astype(np.uint8)
            except Exception:
                pass
        self.detector_gray = np.ascontiguousarray(gray)

    def set_anatomy_mesh(self, verts, faces):
        """设置悬浮在等中心的解剖表面网格。"""
        if verts is None or faces is None or len(faces) == 0:
            self.anatomy_polydata = None
            return
        verts = np.asarray(verts, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int64)
        verts = verts - (verts.min(axis=0) + verts.max(axis=0)) / 2.0
        verts = verts * 1.6  # 示意图中适当放大解剖结构，便于观察

        points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(np.ascontiguousarray(verts), deep=True))
        ids = np.empty((len(faces), 4), dtype=np.int64)
        ids[:, 0] = 3
        ids[:, 1:] = faces
        cells = vtk.vtkCellArray()
        cells.SetCells(len(faces), numpy_to_vtkIdTypeArray(ids.ravel(), deep=True))
        polydata = vtk.vtkPolyData()
        polydata.SetPoints(points)
        polydata.SetPolys(cells)

        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(polydata)
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOn()
        normals.SplittingOff()
        normals.Update()
        self.anatomy_polydata = normals.GetOutput()

    def _add_detector_image(self, detector, normal):
        if self.detector_gray is None:
            return
        gray = self.detector_gray[::-1]  # VTK 原点在左下
        height, width = gray.shape

        image = vtk.vtkImageData()
        image.SetDimensions(width, height, 1)
        image.SetSpacing(420.0 / max(width - 1, 1),
                         315.0 / max(height - 1, 1), 1.0)
        image.SetOrigin(-210.0, -157.5, 0.0)
        scalars = numpy_to_vtk(np.ascontiguousarray(gray).reshape(-1),
                               deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
        scalars.SetNumberOfComponents(1)
        image.GetPointData().SetScalars(scalars)

        actor = vtk.vtkImageActor()
        actor.GetMapper().SetInputData(image)
        actor.GetProperty().SetInterpolationTypeToLinear()

        horizontal = np.array([-normal[1], normal[0], 0.0])
        if np.linalg.norm(horizontal) < 1e-6:
            horizontal = np.array([1.0, 0.0, 0.0])
        horizontal = horizontal / np.linalg.norm(horizontal)
        vertical = np.array([0.0, 0.0, 1.0])
        center = detector + normal * 24.0

        matrix = vtk.vtkMatrix4x4()
        for column, vector in enumerate((horizontal, vertical, normal)):
            matrix.SetElement(0, column, float(vector[0]))
            matrix.SetElement(1, column, float(vector[1]))
            matrix.SetElement(2, column, float(vector[2]))
        matrix.SetElement(0, 3, float(center[0]))
        matrix.SetElement(1, 3, float(center[1]))
        matrix.SetElement(2, 3, float(center[2]))
        actor.SetUserMatrix(matrix)
        self.renderer.AddActor(actor)

    def _add_anatomy(self):
        if self.anatomy_polydata is None:
            return
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(self.anatomy_polydata)
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(0.96, 0.94, 0.90)
        prop.SetInterpolationToPhong()
        prop.SetAmbient(0.22)
        prop.SetDiffuse(0.78)
        prop.SetSpecular(0.25)
        prop.SetSpecularPower(28.0)
        self.renderer.AddActor(actor)

    def _build_scene(self, ssd, sid, angle_deg):
        detector_distance = max(sid - ssd, 50.0)
        theta = np.deg2rad(float(angle_deg))
        normal = np.array([np.sin(theta), -np.cos(theta), 0.0])
        source = normal * ssd
        detector = -normal * detector_distance
        cream = (0.94, 0.93, 0.90)

        # C 形臂：在 (法向, z) 平面内连接球管与探测器的圆弧
        center = normal * (ssd - sid / 2.0)
        radius = sid / 2.0
        angles = np.linspace(-0.08 * np.pi, 1.08 * np.pi, 120)
        arc_points = (center[None, :]
                      + radius * (np.cos(angles)[:, None] * normal[None, :]
                                  + np.sin(angles)[:, None]
                                  * np.array([0.0, 0.0, 1.0])[None, :]))
        vtk_points = vtk.vtkPoints()
        vtk_points.SetData(numpy_to_vtk(
            np.ascontiguousarray(arc_points, dtype=np.float32), deep=True))
        polyline = vtk.vtkPolyLine()
        polyline.GetPointIds().SetNumberOfIds(len(arc_points))
        for index in range(len(arc_points)):
            polyline.GetPointIds().SetId(index, index)
        cells = vtk.vtkCellArray()
        cells.InsertNextCell(polyline)
        arc_polydata = vtk.vtkPolyData()
        arc_polydata.SetPoints(vtk_points)
        arc_polydata.SetLines(cells)
        tube = vtk.vtkTubeFilter()
        tube.SetInputData(arc_polydata)
        tube.SetRadius(60.0)
        tube.SetNumberOfSides(32)
        tube.Update()
        self._add_polydata(tube.GetOutput(), cream, 1.0, 0.35)

        # 圆弧两端圆角
        for endpoint in (arc_points[0], arc_points[-1]):
            cap = vtk.vtkSphereSource()
            cap.SetRadius(60.0)
            cap.SetCenter(*endpoint)
            cap.SetThetaResolution(32)
            cap.SetPhiResolution(20)
            self._add_source(cap, cream, 1.0, 0.35)

        # 球管外壳（圆润椭球，随机架角度旋转）
        housing = vtk.vtkSphereSource()
        housing.SetRadius(1.0)
        housing.SetThetaResolution(64)
        housing.SetPhiResolution(48)
        housing_transform = vtk.vtkTransform()
        housing_transform.Translate(*source)
        housing_transform.RotateZ(float(angle_deg))
        housing_transform.Scale(210.0, 150.0, 175.0)
        housing_filter = vtk.vtkTransformPolyDataFilter()
        housing_filter.SetInputConnection(housing.GetOutputPort())
        housing_filter.SetTransform(housing_transform)
        housing_filter.Update()
        self._add_polydata(housing_filter.GetOutput(), cream, 1.0, 0.45)

        # 焦点标记
        focal = vtk.vtkSphereSource()
        focal.SetRadius(16.0)
        focal.SetCenter(*(source - normal * 150.0))
        self._add_source(focal, (1.0, 0.58, 0.16), 1.0, 0.4)

        # 探测器外框：先按机架角度旋转，再平移到探测器位置
        panel = vtk.vtkCubeSource()
        panel.SetXLength(450.0)
        panel.SetYLength(22.0)
        panel.SetZLength(340.0)
        panel_transform = vtk.vtkTransform()
        panel_transform.Translate(*detector)
        panel_transform.RotateZ(float(angle_deg))
        panel_filter = vtk.vtkTransformPolyDataFilter()
        panel_filter.SetInputConnection(panel.GetOutputPort())
        panel_filter.SetTransform(panel_transform)
        panel_filter.Update()
        self._add_polydata(panel_filter.GetOutput(), (0.86, 0.86, 0.84), 1.0, 0.25)

        # 探测器上贴当前 DRR 图像
        self._add_detector_image(detector, normal)

        # 等中心悬浮的解剖表面
        self._add_anatomy()

        # 等中心标记
        isocenter = vtk.vtkSphereSource()
        isocenter.SetRadius(8.0)
        isocenter.SetCenter(0.0, 0.0, 0.0)
        self._add_source(isocenter, (0.95, 0.30, 0.30), 1.0, 0.3)

    def render(self, ssd_mm=1000.0, sid_mm=1500.0, angle_deg=0.0,
               width=420, height=420):
        ssd = max(float(ssd_mm), 50.0)
        sid = max(float(sid_mm), ssd + 50.0)
        self.window.SetSize(max(int(width), 64), max(int(height), 64))
        self.renderer.RemoveAllViewProps()
        self._build_scene(ssd, sid, angle_deg)

        # 固定观察方向：从球管一侧偏上方观察，能看到 C 形弧和探测器平面
        position = np.array([-0.95, -1.55, 0.70]) * sid
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(0.0, 0.0, 0.0)
        camera.SetViewUp(0.0, -1.0, 0.0)
        camera.SetPosition(*position)
        self.renderer.ResetCamera()
        camera.Zoom(1.02)
        self.renderer.ResetCameraClippingRange()

        self.window.Render()

        window_to_image = vtk.vtkWindowToImageFilter()
        window_to_image.SetInput(self.window)
        window_to_image.SetScale(1)
        window_to_image.ReadFrontBufferOff()
        window_to_image.Update()
        rendered = window_to_image.GetOutput()
        scalars = rendered.GetPointData().GetScalars()
        if scalars is None:
            raise RuntimeError("C 臂离屏渲染没有输出图像")
        dims = rendered.GetDimensions()
        array = vtk_to_numpy(scalars).reshape(dims[1], dims[0], -1)[::-1]
        rgb = np.ascontiguousarray(array[:, :, :3])
        return QImage(rgb.data, dims[0], dims[1], 3 * dims[0],
                      QImage.Format.Format_RGB888).copy()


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

    def update_geometry(self, ssd_mm, sid_mm, angle_deg):
        self.ssd = float(ssd_mm)
        self.sid = float(sid_mm)
        self.angle = float(angle_deg)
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
                                          width, height)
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


def save_array_png(path, array):
    """把浮点数组保存成 8 位灰度 PNG。"""
    data = np.ascontiguousarray(normalize_to_u8(array))
    height, width = data.shape
    image = QImage(data.data, width, height, width,
                   QImage.Format.Format_Grayscale8).copy()
    return bool(image.save(path))


def generate_drr_sequence(volume, spacing, out_dir, angles, energy_kev,
                          ssd_mm, sid_mm, out_width, out_height,
                          detector_pixel_mm, offset_x_mm, offset_y_mm,
                          progress_cb=None):
    """批量生成 DRR 角度序列，返回写出的 PNG 路径列表。"""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    total = max(len(angles), 1)
    for index, angle in enumerate(angles):
        image, _ = drr_project(volume, spacing, angle_deg=float(angle),
                               energy_kev=float(energy_kev), ssd_mm=float(ssd_mm),
                               sid_mm=float(sid_mm),
                               out_width=int(out_width), out_height=int(out_height),
                               detector_pixel_mm=detector_pixel_mm,
                               offset_x_mm=float(offset_x_mm),
                               offset_y_mm=float(offset_y_mm))
        path = os.path.join(
            out_dir, "drr_%03d_%+06.1fdeg.png" % (index, float(angle))
        )
        if not save_array_png(path, image):
            raise RuntimeError("PNG 写入失败：%s" % path)
        paths.append(path)
        if progress_cb is not None:
            progress_cb(int((index + 1) * 100.0 / total))
    return paths


class AlgorithmThread(QThread):
    """后台算法线程，避免批量 DRR 时界面卡死。"""

    progress = Signal(int)
    done = Signal(bool, str, object)

    def __init__(self, func, *args, **kwargs):
        super().__init__()
        self.func = func
        self.args = args
        self.kwargs = kwargs

    def run(self):
        try:
            result = self.func(*self.args, progress_cb=self.progress.emit,
                               **self.kwargs)
            self.done.emit(True, "完成", result)
        except Exception as exc:  # pragma: no cover - 运行时兜底
            self.done.emit(False, "%s: %s" % (type(exc).__name__, exc), None)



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
        self.offset_mm = 0.0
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
        return float(np.arctan2(-float(sample @ row_axis),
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
        self.volume = None if volume is None else np.asarray(volume)
        self.spacing = tuple(float(v) for v in spacing)
        self.overlay = overlay
        if self.volume is None:
            self.index = 0
            self.cursor = None
            self._show_placeholder()
            return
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
        if self.oblique and self.volume is not None:
            self.render()
        else:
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
            center = self.cursor
            if center is None:
                center = tuple(size // 2 for size in self.volume.shape)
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
        handle = QGraphicsEllipseItem(0, 0, 10, 10)
        handle.setPen(handle_pen)
        handle.setBrush(QBrush(QColor(255, 210, 60, 200)))
        handle.setToolTip("拖动旋转十字线（三视图联动）")
        handle.setVisible(False)
        scene.addItem(handle)

        self._h_line = h_line
        self._v_line = v_line
        self._handle_item = handle
        self._update_crosshair()

    def _crosshair_center(self):
        if self.oblique:
            width, height = self._image_size
            return (height / 2.0, width / 2.0)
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
            handle_x = float(np.clip(col + radius * np.cos(angle), 6.0, width - 6.0))
            handle_y = float(np.clip(row + radius * np.sin(angle), 6.0, height - 6.0))
            self._handle_item.setRect(handle_x - 5.0, handle_y - 5.0, 10.0, 10.0)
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
                 - self._row_axis * y_mm)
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
                if ((position.x() - hx) ** 2 + (position.y() - hy) ** 2) <= 144.0:
                    center = self._crosshair_center()
                    if center is not None:
                        self._rotate_center = center
                        self._last_angle = np.degrees(
                            np.arctan2(position.y() - center[0],
                                       position.x() - center[1])
                        )
                    return

            if self.oblique:
                voxel = self._scene_to_voxel(event.position().toPoint())
                if voxel is not None:
                    self.centerChanged.emit(*voxel)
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
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._rotate_center is not None:
            self._rotate_center = None
            self._last_angle = None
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
        self._show_placeholder()

    def set_data(self, volume, spacing, cursor, angles, offset, window=None):
        self.volume = None if volume is None else np.asarray(volume)
        self.spacing = tuple(float(v) for v in spacing)
        self.cursor = tuple(cursor) if cursor is not None else None
        self.angles = tuple(int(v) for v in angles)
        self.offset = int(offset)
        if window is not None:
            self.window_center, self.window_width = float(window[0]), float(window[1])
        if self.volume is None:
            self._show_placeholder()
            return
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
        center = self.cursor
        if center is None:
            center = tuple(size // 2 for size in self.volume.shape)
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
        cx = image.width() / 2.0
        cy = image.height() / 2.0
        self.scene().addLine(cx, 0.0, cx, float(image.height()), pen)
        self.scene().addLine(0.0, cy, float(image.width()), cy, pen)

        self.fitInView(self.scene().sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def _scene_to_voxel(self, position):
        if self.volume is None:
            return None
        point = self.mapToScene(position)
        half = (self._image_size[0] - 1) / 2.0
        x_mm = (point.x() - half) * self._pixel
        y_mm = (point.y() - half) * self._pixel
        world = (self._center_mm + self._col_axis * x_mm
                 - self._row_axis * y_mm)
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


class MeshGraphicsView(QGraphicsView):
    """三维网格显示视图：左键拖动旋转，滚轮缩放。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QBrush(QColor(12, 16, 22)))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.mesh = None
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

    def _show_placeholder(self):
        placeholder = QGraphicsSimpleTextItem("三维视图就绪（执行三维重建后显示模型）")
        placeholder.setBrush(QBrush(QColor(150, 160, 172)))
        placeholder.setPos(16, 16)
        self.scene().addItem(placeholder)

    def set_mesh(self, verts, faces, normals):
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

    def clear_mesh(self):
        self.mesh = None
        self.full_mesh = None
        if self._vtk_renderer is not None:
            try:
                self._vtk_renderer.clear()
            except Exception:
                self._vtk_renderer = None
        self.scene().clear()
        self._show_placeholder()

    def render(self, fast=False):
        if self.mesh is None:
            return
        width = max(64, self.viewport().width() or 640)
        height = max(64, self.viewport().height() or 640)

        image = None
        if self._vtk_renderer is not None:
            try:
                image = self._vtk_renderer.render(
                    width, height, self.azimuth, self.elevation, self.zoom
                )
            except Exception:
                self._vtk_renderer = None

        if image is None:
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
        if self._last_pos is not None and self.mesh is not None:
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
        if self.mesh is not None:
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



# ============================ 主窗口 ============================
class MedSimMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("XLAB")
        self.resize(1440, 900)

        # 全局数据
        self.current_ct = None        # 三维 CT 数据 (z, y, x), 单位 HU
        self.ct_spacing = (1.0, 1.0, 1.0)
        self.current_drr = None       # DRR 二维图像
        self.drr_pixel_mm = (0.3, 0.3)
        self.current_seg2d = None     # 二维分割结果
        self.current_seg3d = None     # 三维分割结果
        self.recon_mesh = None        # (verts, faces, normals)
        self.last_spectrum = None     # (energy, counts)
        self.layer_items = {}         # 图层管理项
        self.measure_enabled = False
        self._slice_cursor = None     # 三视图联动光标 (z, y, x)
        self.mpr_recon_volume = None
        self.mpr_recon_spacing = None
        self.mpr_rotation = np.eye(3)
        self._path_pick_mode = False
        self._path_points = []
        self._batch_thread = None
        self.presets_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "presets.json"
        )

        self._create_menus()
        self._create_toolbar()
        self._create_central_view()
        self._create_left_dock()
        self._create_right_dock()
        self._create_status_bar()

        self.ssd_spin.valueChanged.connect(self._update_carm)
        self.sid_spin.valueChanged.connect(self._update_carm)
        self.angle_spin.valueChanged.connect(self._update_carm)
        self._update_carm()

    # ---------------------------- 顶部菜单与工具栏 ----------------------------
    def _add_action(self, container, text, slot):
        action = QAction(text, self)
        action.triggered.connect(lambda _checked=False, s=slot: s())
        container.addAction(action)
        return action

    def _create_menus(self):
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu("文件")
        self._add_action(file_menu, "导入DICOM序列", self.import_dicom)
        self._add_action(file_menu, "导入NIfTI文件", self.import_nifti)
        file_menu.addSeparator()
        self._add_action(file_menu, "导出影像/模型", self.export_result)
        self._add_action(file_menu, "批量导出DRR序列", self.batch_export_drr)
        file_menu.addSeparator()
        self._add_action(file_menu, "退出", self.close)

        view_menu = menu_bar.addMenu("视图")
        self._add_action(view_menu, "重置三视图", self.reset_slice_views)
        self._add_action(view_menu, "重置二维视图", self.reset_2d_view)
        self._add_action(view_menu, "重置三维视图", self.reset_3d_view)
        self._add_action(view_menu, "四视图布局", self.set_four_view)
        self._add_action(view_menu, "单视图最大化", self.set_single_view)

        tool_menu = menu_bar.addMenu("工具")
        self._add_action(tool_menu, "参数预设管理", self.manage_presets)
        self._add_action(tool_menu, "测量工具", self.enable_measure)

    def _create_toolbar(self):
        toolbar = QToolBar("主工具栏", self)
        toolbar.setIconSize(QSize(24, 24))
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self._add_action(toolbar, "导入数据", self.import_dicom)
        toolbar.addSeparator()
        self._add_action(toolbar, "生成DRR", self.run_drr)
        self._add_action(toolbar, "三维重建", self.run_3d_recon)
        self._add_action(toolbar, "骨骼分割", self.run_bone_seg)
        toolbar.addSeparator()
        self._add_action(toolbar, "导出结果", self.export_result)

    # ---------------------------- 中央多视图显示区 ----------------------------
    def _create_central_view(self):
        self.central_tabs = QTabWidget()

        # --- 三视图（横断/冠状/矢状）+ 三维 ---
        viewer = QWidget()
        viewer_layout = QVBoxLayout(viewer)
        viewer_layout.setContentsMargins(0, 0, 0, 0)
        viewer_layout.setSpacing(1)

        self.slice_axial = SliceView("axial", "横断面 Axial")
        self.slice_coronal = SliceView("coronal", "冠状面 Coronal")
        self.slice_sagittal = SliceView("sagittal", "矢状面 Sagittal")
        self.view_3d = MeshGraphicsView(self)
        self.slice_views = (self.slice_axial, self.slice_coronal, self.slice_sagittal)
        for view in self.slice_views:
            view.set_window(40.0, 400.0)

        for view in self.slice_views:
            view.sliceChanged.connect(self._on_slice_changed)
            view.positionClicked.connect(self._on_slice_clicked)
            view.rotationDelta.connect(self._on_crosshair_rotated)
            view.centerChanged.connect(self._on_slice_center_changed)
            view.offsetChanged.connect(self._on_slice_offset_changed)

        top_splitter = QSplitter(Qt.Orientation.Horizontal)
        top_splitter.addWidget(self._slice_panel(self.slice_axial))
        top_splitter.addWidget(self._slice_panel(self.slice_coronal))
        top_splitter.setSizes([500, 500])

        bottom_splitter = QSplitter(Qt.Orientation.Horizontal)
        bottom_splitter.addWidget(self._slice_panel(self.slice_sagittal))
        bottom_splitter.addWidget(self.view_3d)
        bottom_splitter.setSizes([500, 500])

        self.viewer_splitter = QSplitter(Qt.Orientation.Vertical)
        self.viewer_splitter.addWidget(top_splitter)
        self.viewer_splitter.addWidget(bottom_splitter)
        self.viewer_splitter.setSizes([500, 500])
        viewer_layout.addWidget(self.viewer_splitter)
        self._viewer_top_splitter = top_splitter
        self._viewer_bottom_splitter = bottom_splitter

        # --- DRR / 能谱二维视图 ---
        self.scene_2d = QGraphicsScene(self)
        self.view_2d = MeasureGraphicsView(self.scene_2d, self)
        self.view_2d.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.view_2d.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.view_2d.setFrameShape(QFrame.Shape.NoFrame)
        self.view_2d.setBackgroundBrush(QBrush(QColor(24, 26, 32)))

        drr_widget = QWidget()
        drr_layout = QVBoxLayout(drr_widget)
        drr_layout.setContentsMargins(0, 0, 0, 0)
        drr_layout.addWidget(self.view_2d)

        self.central_tabs.addTab(viewer, "三视图 / 三维")
        self.central_tabs.addTab(drr_widget, "DRR / 能谱")

        self.oblique_path_u = ObliqueView("path_u", self)
        self.oblique_path_v = ObliqueView("path_v", self)
        self.oblique_cross = ObliqueView("cross", self)
        self.oblique_views = (self.oblique_path_u, self.oblique_path_v,
                              self.oblique_cross)

        def oblique_panel(view, title):
            panel = QWidget()
            panel_layout = QVBoxLayout(panel)
            panel_layout.setContentsMargins(0, 0, 0, 0)
            panel_layout.setSpacing(2)
            panel_layout.addWidget(view, 1)
            label = QLabel(title)
            label.setStyleSheet("color: #c8ced8; padding: 2px 4px;")
            panel_layout.addWidget(label)
            view.info_label = label
            view.anglesChanged.connect(self._on_oblique_angles_changed)
            view.offsetChanged.connect(self._on_oblique_offset_changed)
            view.centerChanged.connect(self._on_oblique_center_changed)
            view.pointPicked.connect(self._on_path_point)
            return panel

        panel_u = oblique_panel(self.oblique_path_u, "沿路径 1（u–路径）")
        panel_v = oblique_panel(self.oblique_path_v, "沿路径 2（v–路径）")
        panel_cross = oblique_panel(self.oblique_cross, "垂直路径（截面）")

        help_panel = QWidget()
        help_layout = QVBoxLayout(help_panel)
        help_text = QLabel(
            "路径 / 斜切三视图\n\n"
            "1. 在左侧 MPR 面板点击“路径拾取（在视图中点两个点）”\n"
            "2. 在任一视图点击植入路径起点 A、终点 B\n"
            "3. 三视图会自动对齐到 A→B 方向\n\n"
            "拖动视图旋转平面\n"
            "滚轮沿平面法向翻层\n"
            "单击移动三视图公共中心\n"
            "RX/RY/RZ 滑块可微调角度"
        )
        help_text.setWordWrap(True)
        help_text.setStyleSheet("color: #a8b0bc; padding: 12px;")
        help_text.setAlignment(Qt.AlignmentFlag.AlignTop)
        help_layout.addWidget(help_text)

        top_split = QSplitter(Qt.Orientation.Horizontal)
        top_split.addWidget(panel_u)
        top_split.addWidget(panel_v)
        top_split.setSizes([500, 500])

        bottom_split = QSplitter(Qt.Orientation.Horizontal)
        bottom_split.addWidget(panel_cross)
        bottom_split.addWidget(help_panel)
        bottom_split.setSizes([500, 500])

        oblique_splitter = QSplitter(Qt.Orientation.Vertical)
        oblique_splitter.addWidget(top_split)
        oblique_splitter.addWidget(bottom_split)
        oblique_splitter.setSizes([500, 500])

        oblique_widget = QWidget()
        oblique_layout = QVBoxLayout(oblique_widget)
        oblique_layout.setContentsMargins(0, 0, 0, 0)
        oblique_layout.addWidget(oblique_splitter, 1)
        self.oblique_info_label = QLabel("路径 / 斜切三视图：拖动旋转，滚轮翻层，点击移动中心")
        self.oblique_info_label.setStyleSheet("color: #c8ced8; padding: 4px;")
        oblique_layout.addWidget(self.oblique_info_label)
        self.central_tabs.addTab(oblique_widget, "路径 / 斜切 MPR")

        self.setCentralWidget(self.central_tabs)

    def _slice_panel(self, view):
        """视图 + 右侧垂直拖拉条 + 下方层面文字。"""
        container = QWidget()
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)

        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(4)
        row_layout.addWidget(view, 1)

        slider = QSlider(Qt.Orientation.Vertical)
        slider.setInvertedAppearance(True)
        slider.setRange(0, 0)
        slider.setFixedWidth(18)
        slider.valueChanged.connect(
            lambda value, v=view: self._on_slice_slider_changed(v, value)
        )
        row_layout.addWidget(slider)

        outer.addWidget(row, 1)
        label = QLabel(view.title)
        label.setStyleSheet("color: #c8ced8; padding: 2px 4px;")
        label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        outer.addWidget(label)

        view.slice_slider = slider
        view.info_label = label
        return container

    def _refresh_slice_controls(self):
        for view in self.slice_views:
            slider = getattr(view, "slice_slider", None)
            label = getattr(view, "info_label", None)
            if view.oblique:
                if slider is not None:
                    slider.blockSignals(True)
                    slider.setRange(-150, 150)
                    slider.setValue(int(round(view.offset_mm)))
                    slider.blockSignals(False)
                if label is not None:
                    rx, ry, rz = euler_from_rotation(view.rotation)
                    label.setText(
                        "%s · 斜切 RX %.0f° RY %.0f° RZ %.0f° · 偏移 %d mm"
                        % (view.title, rx, ry, rz, int(round(view.offset_mm)))
                    )
            else:
                if slider is not None:
                    slider.blockSignals(True)
                    slider.setRange(0, max(view.max_index() - 1, 0))
                    slider.setValue(view.index)
                    slider.blockSignals(False)
                if label is not None:
                    label.setText(view.info_text())

    # ---------------------------- 三视图联动 ----------------------------
    def _mpr_volume(self):
        """返回 MPR 使用的体数据、间距与叠加分割。"""
        if (hasattr(self, "mpr_use_recon_check")
                and self.mpr_use_recon_check.isChecked()
                and self.mpr_recon_volume is not None):
            return self.mpr_recon_volume, self.mpr_recon_spacing, None
        return self.current_ct, self.ct_spacing, self.current_seg3d

    def _default_slice_cursor(self):
        if self.current_ct is None:
            return None
        nz, ny, nx = self.current_ct.shape
        return (nz // 2, ny // 2, nx // 2)

    def _apply_slice_cursor(self):
        volume, _, _ = self._mpr_volume()
        if volume is None or self._slice_cursor is None:
            return
        z, y, x = self._slice_cursor
        for view, index in ((self.slice_axial, z),
                            (self.slice_coronal, y),
                            (self.slice_sagittal, x)):
            if not view.oblique:
                view.set_index(index, emit=False)
            view.set_cursor(self._slice_cursor)
        self._update_mpr_controls()
        self._refresh_slice_controls()
        self._update_oblique()

    def _update_slice_views(self, reset=False):
        """把当前 CT / 分割结果同步到三视图。"""
        volume, spacing, overlay = self._mpr_volume()
        if volume is None:
            for view in self.slice_views:
                view.update_data(None, spacing, None)
            self._slice_cursor = None
            self._refresh_slice_controls()
            self._update_oblique()
            return
        for view in self.slice_views:
            view.update_data(volume, spacing, overlay, reset=reset)
        if reset:
            self.mpr_rotation = np.eye(3)
            for view in self.slice_views:
                view.rotation = np.eye(3)
                view.display_rotation = np.eye(3)
                view.oblique = False
                view.offset_mm = 0.0
                view.setVisible(True)
            self._sync_angle_sliders_from_rotation()
            self._update_carm_anatomy()
        if reset or self._slice_cursor is None:
            self._slice_cursor = self._default_slice_cursor()
        self._apply_slice_cursor()
        self.central_tabs.setCurrentIndex(0)

    def _set_slice_cursor(self, z, y, x):
        volume, spacing, _ = self._mpr_volume()
        if volume is None:
            return
        nz, ny, nx = volume.shape
        cursor = (int(np.clip(z, 0, nz - 1)),
                  int(np.clip(y, 0, ny - 1)),
                  int(np.clip(x, 0, nx - 1)))
        self._slice_cursor = cursor
        self._apply_slice_cursor()
        self.status_bar.showMessage(
            "光标位置 z=%d y=%d x=%d，CT 值 %.0f HU"
            % (cursor[0], cursor[1], cursor[2], float(volume[cursor]))
        )

    def _on_slice_changed(self, orientation, index):
        if self.current_ct is None:
            return
        cursor = self._slice_cursor or self._default_slice_cursor()
        z, y, x = cursor
        if orientation == "axial":
            z = index
        elif orientation == "coronal":
            y = index
        else:
            x = index
        self._set_slice_cursor(z, y, x)

    def _on_slice_clicked(self, z, y, x):
        self._set_slice_cursor(z, y, x)

    def _on_slice_slider_changed(self, view, value):
        if view.oblique:
            view.set_offset(value)
            self._refresh_slice_controls()
        else:
            view.set_index(value)

    def _on_slice_offset_changed(self, orientation, offset):
        view = next((v for v in self.slice_views
                     if v.orientation == orientation), None)
        if view is None:
            return
        slider = getattr(view, "slice_slider", None)
        if slider is not None:
            slider.blockSignals(True)
            slider.setValue(int(offset))
            slider.blockSignals(False)
        self._refresh_slice_controls()

    def _apply_rotation_to_main(self, reset_display=False):
        for view in self.slice_views:
            if reset_display:
                view.display_rotation = np.eye(3)
            view.set_rotation(self.mpr_rotation)
        self._refresh_slice_controls()

    def _sync_angle_sliders_from_rotation(self):
        if not hasattr(self, "oblique_rx_slider"):
            return
        rx, ry, rz = euler_from_rotation(self.mpr_rotation)
        for slider, value in ((self.oblique_rx_slider, rx),
                              (self.oblique_ry_slider, ry),
                              (self.oblique_rz_slider, rz)):
            slider.blockSignals(True)
            slider.setValue(int(round(value)))
            slider.blockSignals(False)

    def _on_crosshair_rotated(self, orientation, delta):
        plane = {"axial": "cross", "coronal": "path_u",
                 "sagittal": "path_v"}.get(orientation, "cross")
        active = next((v for v in self.slice_views
                       if v.orientation == orientation), None)
        local_alpha = float(delta) if plane == "path_u" else -float(delta)
        if active is not None:
            if plane == "path_u":
                cancel = rotation_from_euler((0.0, -local_alpha, 0.0))
            elif plane == "path_v":
                cancel = rotation_from_euler((-local_alpha, 0.0, 0.0))
            else:
                cancel = rotation_from_euler((0.0, 0.0, -local_alpha))
            active.display_rotation = active.display_rotation @ cancel
        _, _, axis = oblique_axes_matrix(self.mpr_rotation, plane)
        self.mpr_rotation = (rotation_about_axis(axis, local_alpha)
                             @ self.mpr_rotation)
        self._apply_rotation_to_main()
        self._sync_angle_sliders_from_rotation()
        self._update_oblique()

    def _on_slice_center_changed(self, z, y, x):
        for view in self.slice_views:
            if view.oblique:
                view.offset_mm = 0.0
        self._set_slice_cursor(z, y, x)

    def _on_angle_sliders_changed(self, *_):
        if not hasattr(self, "oblique_rx_slider"):
            return
        self.mpr_rotation = rotation_from_euler(
            (self.oblique_rx_slider.value(),
             self.oblique_ry_slider.value(),
             self.oblique_rz_slider.value())
        )
        self._apply_rotation_to_main(reset_display=True)
        self._apply_slice_cursor()

    def _reset_mpr_rotation(self):
        if self.current_ct is None:
            self.status_bar.showMessage("还没有体数据，无法恢复正交方向")
            return
        self.mpr_rotation = np.eye(3)
        for view in self.slice_views:
            view.display_rotation = np.eye(3)
            view.offset_mm = 0.0
        self._sync_angle_sliders_from_rotation()
        self._apply_rotation_to_main()
        self._apply_slice_cursor()
        self.status_bar.showMessage("三视图已恢复正交方向（中心位置保持不变）")

    def reset_slice_views(self):
        if self.current_ct is None:
            self.status_bar.showMessage("还没有体数据，无法重置三视图")
            return
        self.mpr_rotation = np.eye(3)
        for view in self.slice_views:
            view.display_rotation = np.eye(3)
            view.offset_mm = 0.0
            view.set_rotation(self.mpr_rotation)
        self._sync_angle_sliders_from_rotation()
        self._slice_cursor = self._default_slice_cursor()
        self._apply_slice_cursor()
        self.central_tabs.setCurrentIndex(0)
        self.status_bar.showMessage("三视图已重置到中心层面（正交方向）")



    # ---------------------------- 左侧功能面板 ----------------------------
    def _create_left_dock(self):
        dock = QDockWidget("功能面板", self)
        dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        dock.setMinimumWidth(320)

        self.tab_widget = QTabWidget()
        self.tab_widget.addTab(self._tab_drr(), "DRR成像")
        self.tab_widget.addTab(self._tab_phantom(), "模体仿真")
        self.tab_widget.addTab(self._tab_spectrum(), "能谱仿真")
        self.tab_widget.addTab(self._tab_segment(), "图像分割")
        self.tab_widget.addTab(self._tab_3d(), "三维重建")
        self.tab_widget.addTab(self._tab_mpr(), "MPR 多平面")

        dock.setWidget(self.tab_widget)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        self.left_dock = dock

    def _spin(self, minimum, maximum, value, suffix="", step=1.0, decimals=1):
        spin = QDoubleSpinBox()
        spin.setRange(float(minimum), float(maximum))
        spin.setValue(float(value))
        spin.setSingleStep(float(step))
        spin.setDecimals(int(decimals))
        if suffix:
            spin.setSuffix(suffix)
        return spin

    def _int_spin(self, minimum, maximum, value, suffix="", step=1):
        spin = QSpinBox()
        spin.setRange(int(minimum), int(maximum))
        spin.setValue(int(value))
        spin.setSingleStep(int(step))
        if suffix:
            spin.setSuffix(suffix)
        return spin

    # --- DRR成像选项卡 ---
    def _tab_drr(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        data_group = QGroupBox("数据导入")
        data_layout = QVBoxLayout()
        btn_dicom = QPushButton("导入 DICOM 序列")
        btn_dicom.clicked.connect(self.import_dicom)
        btn_nifti = QPushButton("导入 NIfTI 文件")
        btn_nifti.clicked.connect(self.import_nifti)
        data_layout.addWidget(btn_dicom)
        data_layout.addWidget(btn_nifti)
        data_group.setLayout(data_layout)
        layout.addWidget(data_group)

        geo_group = QGroupBox("成像几何参数")
        geo_layout = QVBoxLayout()
        self.ssd_spin = self._spin(300, 2000, 1000, " mm", 10.0, 0)
        geo_layout.addWidget(QLabel("源皮距 (SSD):"))
        geo_layout.addWidget(self.ssd_spin)
        self.sid_spin = self._spin(400, 2500, 1500, " mm", 10.0, 0)
        geo_layout.addWidget(QLabel("源像距 (SID):"))
        geo_layout.addWidget(self.sid_spin)
        self.angle_spin = self._spin(-180, 180, 0, " °", 1.0, 1)
        geo_layout.addWidget(QLabel("机架旋转角度:"))
        geo_layout.addWidget(self.angle_spin)
        geo_group.setLayout(geo_layout)
        layout.addWidget(geo_group)

        img_group = QGroupBox("图像参数")
        img_layout = QVBoxLayout()

        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("输出宽:"))
        self.drr_width_spin = self._int_spin(64, 4096, 512, " px", 16)
        size_row.addWidget(self.drr_width_spin)
        size_row.addWidget(QLabel("高:"))
        self.drr_height_spin = self._int_spin(64, 4096, 512, " px", 16)
        size_row.addWidget(self.drr_height_spin)
        img_layout.addLayout(size_row)

        spacing_row = QHBoxLayout()
        spacing_row.addWidget(QLabel("像素间距 X:"))
        self.drr_pixel_x_spin = self._spin(0.02, 5.0, 0.3, " mm", 0.01, 3)
        spacing_row.addWidget(self.drr_pixel_x_spin)
        spacing_row.addWidget(QLabel("Y:"))
        self.drr_pixel_y_spin = self._spin(0.02, 5.0, 0.3, " mm", 0.01, 3)
        spacing_row.addWidget(self.drr_pixel_y_spin)
        img_layout.addLayout(spacing_row)

        offset_row = QHBoxLayout()
        offset_row.addWidget(QLabel("探测器偏移 X:"))
        self.drr_offset_x_spin = self._spin(-500, 500, 0, " mm", 1.0, 1)
        offset_row.addWidget(self.drr_offset_x_spin)
        offset_row.addWidget(QLabel("Y:"))
        self.drr_offset_y_spin = self._spin(-500, 500, 0, " mm", 1.0, 1)
        offset_row.addWidget(self.drr_offset_y_spin)
        img_layout.addLayout(offset_row)

        self.drr_auto_spacing_check = QCheckBox("自动像素间距（铺满视场）")
        self.drr_auto_spacing_check.setChecked(True)
        self.drr_auto_spacing_check.toggled.connect(self._update_drr_spacing_enabled)
        img_layout.addWidget(self.drr_auto_spacing_check)
        self._update_drr_spacing_enabled(True)

        self.angle_count_spin = QSpinBox()
        self.angle_count_spin.setRange(3, 360)
        self.angle_count_spin.setValue(60)
        self.angle_count_spin.setSuffix(" 张")
        img_layout.addWidget(QLabel("批量角度数 (-90° ~ +90°):"))
        img_layout.addWidget(self.angle_count_spin)
        img_group.setLayout(img_layout)
        layout.addWidget(img_group)

        btn_drr = QPushButton("生成 DRR 影像")
        btn_drr.setStyleSheet("QPushButton { padding: 10px; font-weight: bold; }")
        btn_drr.clicked.connect(self.run_drr)
        layout.addWidget(btn_drr)

        btn_batch = QPushButton("批量生成角度序列")
        btn_batch.clicked.connect(self.batch_drr)
        layout.addWidget(btn_batch)

        layout.addStretch()
        return widget

    # --- 模体仿真选项卡 ---
    def _tab_phantom(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        phantom_group = QGroupBox("模体类型")
        phantom_layout = QVBoxLayout()
        self.phantom_combo = QComboBox()
        self.phantom_combo.addItems([
            "Shepp-Logan 头部模体", "Catphan 质控模体",
            "数字骨盆模体", "均匀水模体", "自定义模体",
        ])
        phantom_layout.addWidget(self.phantom_combo)
        phantom_group.setLayout(phantom_layout)
        layout.addWidget(phantom_group)

        param_group = QGroupBox("模体参数")
        param_layout = QVBoxLayout()
        self.phantom_size_spin = self._spin(80, 500, 200, " mm", 10.0, 0)
        param_layout.addWidget(QLabel("模体直径 / 视场:"))
        param_layout.addWidget(self.phantom_size_spin)

        self.volume_res_combo = QComboBox()
        self.volume_res_combo.addItems(["96x96x96", "128x128x128", "160x160x160"])
        self.volume_res_combo.setCurrentText("128x128x128")
        param_layout.addWidget(QLabel("体数据分辨率:"))
        param_layout.addWidget(self.volume_res_combo)
        param_group.setLayout(param_layout)
        layout.addWidget(param_group)

        btn_gen = QPushButton("生成数字模体")
        btn_gen.setStyleSheet("QPushButton { padding: 10px; font-weight: bold; }")
        btn_gen.clicked.connect(self.generate_phantom)
        layout.addWidget(btn_gen)

        layout.addStretch()
        return widget

    # --- 能谱仿真选项卡 ---
    def _tab_spectrum(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        spec_group = QGroupBox("X射线能谱参数")
        spec_layout = QVBoxLayout()
        self.kv_spin = self._spin(40, 150, 80, " kVp", 5.0, 0)
        spec_layout.addWidget(QLabel("管电压:"))
        spec_layout.addWidget(self.kv_spin)

        self.filter_combo = QComboBox()
        self.filter_combo.addItems(list(_FILTERS.keys()))
        spec_layout.addWidget(QLabel("附加滤过:"))
        spec_layout.addWidget(self.filter_combo)
        spec_group.setLayout(spec_layout)
        layout.addWidget(spec_group)

        btn_spec = QPushButton("生成能谱曲线")
        btn_spec.clicked.connect(self.generate_spectrum)
        layout.addWidget(btn_spec)

        btn_spec_drr = QPushButton("能谱DRR成像")
        btn_spec_drr.setStyleSheet("QPushButton { padding: 10px; font-weight: bold; }")
        btn_spec_drr.clicked.connect(self.run_spectral_drr)
        layout.addWidget(btn_spec_drr)

        layout.addStretch()
        return widget



    # --- 图像分割选项卡 ---
    def _tab_segment(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        mode_group = QGroupBox("分割模式")
        mode_layout = QVBoxLayout()
        self.seg_mode_combo = QComboBox()
        self.seg_mode_combo.addItems(["二维X光骨骼分割", "三维CT骨组织分割"])
        mode_layout.addWidget(self.seg_mode_combo)
        mode_group.setLayout(mode_layout)
        layout.addWidget(mode_group)

        method_group = QGroupBox("分割算法")
        method_layout = QVBoxLayout()
        self.seg_method_combo = QComboBox()
        self.seg_method_combo.addItems(["阈值分割", "区域生长", "深度学习模型", "手动勾画"])
        method_layout.addWidget(self.seg_method_combo)
        method_group.setLayout(method_layout)
        layout.addWidget(method_group)

        thresh_group = QGroupBox("阈值参数")
        thresh_layout = QVBoxLayout()
        self.thresh_min = self._spin(-1000, 3000, 200, " HU", 10.0, 0)
        thresh_layout.addWidget(QLabel("骨阈值下限:"))
        thresh_layout.addWidget(self.thresh_min)
        thresh_group.setLayout(thresh_layout)
        layout.addWidget(thresh_group)

        btn_seg = QPushButton("执行骨骼分割")
        btn_seg.setStyleSheet("QPushButton { padding: 10px; font-weight: bold; }")
        btn_seg.clicked.connect(self.run_bone_seg)
        layout.addWidget(btn_seg)

        btn_refine = QPushButton("分割结果后处理")
        btn_refine.clicked.connect(self.refine_segment)
        layout.addWidget(btn_refine)

        layout.addStretch()
        return widget

    # --- 三维重建选项卡 ---
    def _tab_3d(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        method_group = QGroupBox("重建方式")
        method_layout = QVBoxLayout()
        self.recon_method = QComboBox()
        self.recon_method.addItems(["面绘制 (Marching Cubes)", "体绘制 (MIP)"])
        method_layout.addWidget(self.recon_method)
        method_group.setLayout(method_layout)
        layout.addWidget(method_group)

        param_group = QGroupBox("重建参数")
        param_layout = QVBoxLayout()
        self.recon_thresh = self._spin(-1000, 3000, 200, " HU", 10.0, 0)
        param_layout.addWidget(QLabel("等值面 / 骨阈值:"))
        param_layout.addWidget(self.recon_thresh)

        self.recon_res_combo = QComboBox()
        self.recon_res_combo.addItems(["64x64x64", "96x96x96",
                                       "128x128x128", "160x160x160",
                                       "192x192x192"])
        self.recon_res_combo.setCurrentText("128x128x128")
        param_layout.addWidget(QLabel("重建体素上限（不超过原始分辨率）:"))
        param_layout.addWidget(self.recon_res_combo)

        self.recon_shape_edit = QLineEdit("")
        self.recon_shape_edit.setPlaceholderText("X×Y×Z，留空=原始分辨率")
        param_layout.addWidget(QLabel("输出分辨率 X×Y×Z（留空=原始）:"))
        param_layout.addWidget(self.recon_shape_edit)

        self.recon_spacing_edit = QLineEdit("")
        self.recon_spacing_edit.setPlaceholderText("X×Y×Z mm，留空=原始间距")
        param_layout.addWidget(QLabel("输出体素间距 X×Y×Z (mm，留空=原始):"))
        param_layout.addWidget(self.recon_spacing_edit)
        hint = QLabel("提示：分辨率 × 间距共同决定重建视场。")
        hint.setStyleSheet("color: #888;")
        param_layout.addWidget(hint)

        self.smooth_check = QCheckBox("启用表面平滑")
        self.smooth_check.setChecked(True)
        param_layout.addWidget(self.smooth_check)
        param_group.setLayout(param_layout)
        layout.addWidget(param_group)

        btn_recon = QPushButton("执行三维重建")
        btn_recon.setStyleSheet("QPushButton { padding: 10px; font-weight: bold; }")
        btn_recon.clicked.connect(self.run_3d_recon)
        layout.addWidget(btn_recon)

        layout.addStretch()
        return widget

    # --- MPR 多平面选项卡 ---
    def _tab_mpr(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        nav_group = QGroupBox("MPR 层号定位")
        nav_layout = QVBoxLayout()
        self.mpr_axial_spin = self._int_spin(0, 9999, 0, "", 1)
        self.mpr_coronal_spin = self._int_spin(0, 9999, 0, "", 1)
        self.mpr_sagittal_spin = self._int_spin(0, 9999, 0, "", 1)
        for text, spin in (("横断面 Z:", self.mpr_axial_spin),
                           ("冠状面 Y:", self.mpr_coronal_spin),
                           ("矢状面 X:", self.mpr_sagittal_spin)):
            row = QHBoxLayout()
            row.addWidget(QLabel(text))
            row.addWidget(spin)
            nav_layout.addLayout(row)
        nav_group.setLayout(nav_layout)
        layout.addWidget(nav_group)

        self.mpr_use_recon_check = QCheckBox(
            "MPR 使用三维重建数据（输出分辨率/间距）"
        )
        self.mpr_use_recon_check.toggled.connect(
            lambda _checked: self._update_slice_views(reset=True)
        )
        layout.addWidget(self.mpr_use_recon_check)

        window_group = QGroupBox("窗宽 / 窗位（拖动滑块）")
        window_layout = QVBoxLayout()
        self.mpr_window_spin = QSlider(Qt.Orientation.Horizontal)
        self.mpr_window_spin.setRange(10, 4000)
        self.mpr_window_spin.setValue(400)
        self.mpr_window_label = QLabel("窗宽: 400 HU")
        row = QHBoxLayout()
        row.addWidget(QLabel("窗宽"))
        row.addWidget(self.mpr_window_spin, 1)
        row.addWidget(self.mpr_window_label)
        window_layout.addLayout(row)

        self.mpr_level_spin = QSlider(Qt.Orientation.Horizontal)
        self.mpr_level_spin.setRange(-1000, 3000)
        self.mpr_level_spin.setValue(40)
        self.mpr_level_label = QLabel("窗位: 40 HU")
        row = QHBoxLayout()
        row.addWidget(QLabel("窗位"))
        row.addWidget(self.mpr_level_spin, 1)
        row.addWidget(self.mpr_level_label)
        window_layout.addLayout(row)
        window_group.setLayout(window_layout)
        layout.addWidget(window_group)

        oblique_group = QGroupBox("任意角度斜切面")
        oblique_layout = QVBoxLayout()
        rotate_hint = QLabel(
            "提示：三视图中的黄色圆点可拖动旋转十字线，三视图同步倾斜；"
            "重置三视图恢复正交。"
        )
        rotate_hint.setWordWrap(True)
        rotate_hint.setStyleSheet("color: #788;")
        oblique_layout.addWidget(rotate_hint)
        reset_rotation_button = QPushButton("恢复正交方向（不改变中心）")
        reset_rotation_button.clicked.connect(self._reset_mpr_rotation)
        oblique_layout.addWidget(reset_rotation_button)
        self.oblique_rx_slider = QSlider(Qt.Orientation.Horizontal)
        self.oblique_ry_slider = QSlider(Qt.Orientation.Horizontal)
        self.oblique_rz_slider = QSlider(Qt.Orientation.Horizontal)
        self.oblique_rx_label = QLabel("RX: 0°")
        self.oblique_ry_label = QLabel("RY: 0°")
        self.oblique_rz_label = QLabel("RZ: 0°")
        for name, slider, label in (
            ("RX", self.oblique_rx_slider, self.oblique_rx_label),
            ("RY", self.oblique_ry_slider, self.oblique_ry_label),
            ("RZ", self.oblique_rz_slider, self.oblique_rz_label),
        ):
            slider.setRange(-90, 90)
            slider.setValue(0)
            row = QHBoxLayout()
            row.addWidget(QLabel(name))
            row.addWidget(slider, 1)
            row.addWidget(label)
            oblique_layout.addLayout(row)
        self.oblique_rz_slider.setRange(-180, 180)

        self.oblique_offset_slider = QSlider(Qt.Orientation.Horizontal)
        self.oblique_offset_slider.setRange(-150, 150)
        self.oblique_offset_slider.setValue(0)
        self.oblique_offset_label = QLabel("偏移: 0 mm")
        row = QHBoxLayout()
        row.addWidget(QLabel("偏移"))
        row.addWidget(self.oblique_offset_slider, 1)
        row.addWidget(self.oblique_offset_label)
        oblique_layout.addLayout(row)

        self.path_pick_button = QPushButton("路径拾取（在视图中点两个点）")
        self.path_pick_button.setCheckable(True)
        self.path_pick_button.toggled.connect(self._set_path_pick_mode)
        oblique_layout.addWidget(self.path_pick_button)

        self.path_info_label = QLabel("路径点：未设置")
        self.path_info_label.setStyleSheet("color: #888;")
        oblique_layout.addWidget(self.path_info_label)

        self.path_clear_button = QPushButton("清除路径点")
        self.path_clear_button.clicked.connect(self._clear_path_points)
        oblique_layout.addWidget(self.path_clear_button)

        btn_oblique = QPushButton("查看路径 / 斜切三视图")
        btn_oblique.clicked.connect(
            lambda: self.central_tabs.setCurrentIndex(2)
        )
        oblique_layout.addWidget(btn_oblique)
        oblique_group.setLayout(oblique_layout)
        layout.addWidget(oblique_group)

        hint = QLabel("滚轮可快速翻层，点击任一视图可定位；三个切面十字线联动。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #888;")
        layout.addWidget(hint)

        btn_reset = QPushButton("MPR 重置到中心")
        btn_reset.clicked.connect(self.reset_slice_views)
        layout.addWidget(btn_reset)

        layout.addStretch()

        for spin in (self.mpr_axial_spin, self.mpr_coronal_spin,
                     self.mpr_sagittal_spin):
            spin.valueChanged.connect(self._on_mpr_spin_changed)
        self.mpr_window_spin.valueChanged.connect(self._apply_mpr_window)
        self.mpr_level_spin.valueChanged.connect(self._apply_mpr_window)
        for slider in (self.oblique_rx_slider, self.oblique_ry_slider,
                       self.oblique_rz_slider):
            slider.valueChanged.connect(self._on_angle_sliders_changed)
        self.oblique_offset_slider.valueChanged.connect(self._update_oblique)
        self._apply_mpr_window()
        self._update_oblique()
        return widget

    # ---------------------------- 右侧层管理器 ----------------------------
    def _create_right_dock(self):
        dock = QDockWidget("图层管理", self)
        dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        dock.setMinimumWidth(200)

        self.layer_list = QListWidget()
        dock.setWidget(self.layer_list)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.right_dock = dock

        self.carm_dock = QDockWidget("C臂几何", self)
        self.carm_dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea)
        self.carm_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.carm_dock.setMinimumHeight(260)
        self.carm_view = CArmView()
        self.carm_dock.setWidget(self.carm_view)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.carm_dock)
        self.splitDockWidget(self.right_dock, self.carm_dock,
                             Qt.Orientation.Vertical)
        self.resizeDocks([self.right_dock, self.carm_dock], [220, 380],
                         Qt.Orientation.Vertical)
        self.resizeDocks([self.right_dock, self.carm_dock], [330, 330],
                         Qt.Orientation.Horizontal)

    def _update_carm(self, *_):
        if hasattr(self, "carm_view"):
            self.carm_view.update_geometry(self.ssd_spin.value(),
                                           self.sid_spin.value(),
                                           self.angle_spin.value())

    def _update_carm_anatomy(self):
        if not hasattr(self, "carm_view"):
            return
        if self.current_ct is None:
            self.carm_view.set_anatomy_mesh(None, None)
            return
        try:
            verts, faces, _ = marching_cubes_mesh(
                self.current_ct, self.ct_spacing,
                float(self.recon_thresh.value()),
                max_dim=64, smooth=True,
            )
        except Exception:
            self.carm_view.set_anatomy_mesh(None, None)
            return
        self.carm_view.set_anatomy_mesh(verts, faces)

    def _on_mpr_spin_changed(self, *_):
        if self.current_ct is None:
            return
        self._set_slice_cursor(self.mpr_axial_spin.value(),
                               self.mpr_coronal_spin.value(),
                               self.mpr_sagittal_spin.value())

    def _apply_mpr_window(self, *_):
        if not hasattr(self, "mpr_window_spin"):
            return
        center = float(self.mpr_level_spin.value())
        width = max(float(self.mpr_window_spin.value()), 1.0)
        if hasattr(self, "mpr_window_label"):
            self.mpr_window_label.setText("窗宽: %d HU" % int(width))
            self.mpr_level_label.setText("窗位: %d HU" % int(center))
        for view in self.slice_views:
            view.set_window(center, width)
        if hasattr(self, "oblique_views"):
            for view in self.oblique_views:
                view.set_window(center, width)
        self._update_oblique()

    def _on_oblique_angles_changed(self, rx, ry, rz):
        for slider, value in ((self.oblique_rx_slider, rx),
                              (self.oblique_ry_slider, ry),
                              (self.oblique_rz_slider, rz)):
            slider.blockSignals(True)
            slider.setValue(int(value))
            slider.blockSignals(False)
        self._update_oblique()

    def _on_oblique_offset_changed(self, offset):
        self.oblique_offset_slider.blockSignals(True)
        self.oblique_offset_slider.setValue(int(offset))
        self.oblique_offset_slider.blockSignals(False)
        self._update_oblique()

    def _update_oblique(self, *_):
        if not hasattr(self, "oblique_views"):
            return
        volume, spacing, _ = self._mpr_volume()
        if volume is None:
            for view in self.oblique_views:
                view.clear()
            if hasattr(self, "oblique_info_label"):
                self.oblique_info_label.setText("路径 / 斜切三视图：等待数据…")
            return
        cursor = self._slice_cursor or self._default_slice_cursor()
        angles = (self.oblique_rx_slider.value(),
                  self.oblique_ry_slider.value(),
                  self.oblique_rz_slider.value())
        offset = self.oblique_offset_slider.value()
        window = (self.mpr_level_spin.value(), self.mpr_window_spin.value())
        for view in self.oblique_views:
            view.set_data(volume, spacing, cursor, angles, offset, window)

        titles = ("沿路径 1", "沿路径 2", "垂直路径")
        for view, title in zip(self.oblique_views, titles):
            if hasattr(view, "info_label"):
                view.info_label.setText(
                    "%s   RX %d°  RY %d°  RZ %d°"
                    % (title, angles[0], angles[1], angles[2])
                )
        if hasattr(self, "oblique_rx_label"):
            self.oblique_rx_label.setText("RX: %d°" % angles[0])
            self.oblique_ry_label.setText("RY: %d°" % angles[1])
            self.oblique_rz_label.setText("RZ: %d°" % angles[2])
            self.oblique_offset_label.setText("偏移: %d mm" % offset)
            self.oblique_info_label.setText(
                "斜切三视图  RX %d°  RY %d°  RZ %d°  偏移 %d mm  "
                "中心 (z=%d, y=%d, x=%d)"
                % (angles[0], angles[1], angles[2], offset,
                   cursor[0], cursor[1], cursor[2])
            )

    def _on_oblique_center_changed(self, z, y, x):
        self._set_slice_cursor(z, y, x)

    def _set_path_pick_mode(self, enabled=True, *_):
        self._path_pick_mode = bool(enabled)
        self._path_points = []
        for view in self.oblique_views:
            view.set_pick_enabled(enabled)
        if enabled:
            self.central_tabs.setCurrentIndex(2)
            if hasattr(self, "path_info_label"):
                self.path_info_label.setText("路径拾取：请点击起点 A")
            self.status_bar.showMessage("路径拾取：在斜切三视图中点击路径起点 A")
        elif hasattr(self, "path_info_label"):
            self.path_info_label.setText("路径点：未设置")

    def _on_path_point(self, z, y, x):
        if not self._path_pick_mode:
            return
        self._path_points.append((z, y, x))
        if len(self._path_points) == 1:
            if hasattr(self, "path_info_label"):
                self.path_info_label.setText(
                    "路径点：A=(%d, %d, %d)，请点击终点 B" % (z, y, x)
                )
            self.status_bar.showMessage("起点 A 已设置，请点击路径终点 B")
            return
        a, b = self._path_points[-2], self._path_points[-1]
        if hasattr(self, "path_info_label"):
            self.path_info_label.setText(
                "路径点：A=(%d, %d, %d)  B=(%d, %d, %d)" % (a + b)
            )
        self._align_to_path()

    def _clear_path_points(self, *_):
        self._path_points = []
        self._path_pick_mode = False
        if hasattr(self, "oblique_views"):
            for view in self.oblique_views:
                view.set_pick_enabled(False)
        if hasattr(self, "path_pick_button"):
            self.path_pick_button.blockSignals(True)
            self.path_pick_button.setChecked(False)
            self.path_pick_button.blockSignals(False)
        if hasattr(self, "path_info_label"):
            self.path_info_label.setText("路径点：未设置")

    def _align_to_path(self):
        if len(self._path_points) < 2:
            return
        volume, spacing, _ = self._mpr_volume()
        if volume is None:
            return
        a, b = self._path_points[-2], self._path_points[-1]
        dz, dy, dx = spacing
        pa = np.array([a[2] * dx, a[1] * dy, a[0] * dz], dtype=np.float64)
        pb = np.array([b[2] * dx, b[1] * dy, b[0] * dz], dtype=np.float64)
        direction = pb - pa
        length = float(np.linalg.norm(direction))
        if length < 1e-6:
            self.status_bar.showMessage("路径两点重合，无法对齐")
            return
        direction /= length
        up = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(up, direction))) > 0.95:
            up = np.array([0.0, 1.0, 0.0])
        u_axis = np.cross(up, direction)
        u_axis /= max(np.linalg.norm(u_axis), 1e-9)
        v_axis = np.cross(direction, u_axis)
        rotation = np.column_stack([u_axis, v_axis, direction])

        ry = np.rad2deg(np.arcsin(np.clip(-rotation[2, 0], -1.0, 1.0)))
        rx = np.rad2deg(np.arctan2(rotation[2, 1], rotation[2, 2]))
        rz = np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0]))
        self.mpr_rotation = rotation
        self._sync_angle_sliders_from_rotation()
        self._apply_rotation_to_main(reset_display=True)

        center = (pa + pb) / 2.0
        z = int(round(center[2] / dz))
        y = int(round(center[1] / dy))
        x = int(round(center[0] / dx))
        self._set_slice_cursor(z, y, x)

        self._path_pick_mode = False
        if hasattr(self, "path_pick_button"):
            self.path_pick_button.blockSignals(True)
            self.path_pick_button.setChecked(False)
            self.path_pick_button.blockSignals(False)
        for view in self.oblique_views:
            view.set_pick_enabled(False)
        self.central_tabs.setCurrentIndex(2)
        self.status_bar.showMessage(
            "已按路径对齐：方向 (%.2f, %.2f, %.2f)，中心 (z=%d, y=%d, x=%d)"
            % (direction[0], direction[1], direction[2], z, y, x)
        )

    def _update_mpr_controls(self):
        volume, _, _ = self._mpr_volume()
        if not hasattr(self, "mpr_axial_spin") or volume is None:
            return
        nz, ny, nx = volume.shape
        for spin, maximum in ((self.mpr_axial_spin, nz - 1),
                              (self.mpr_coronal_spin, ny - 1),
                              (self.mpr_sagittal_spin, nx - 1)):
            spin.blockSignals(True)
            spin.setRange(0, max(int(maximum), 0))
            spin.blockSignals(False)
        if self._slice_cursor is not None:
            z, y, x = self._slice_cursor
            for spin, value in ((self.mpr_axial_spin, z),
                                (self.mpr_coronal_spin, y),
                                (self.mpr_sagittal_spin, x)):
                spin.blockSignals(True)
                spin.setValue(int(value))
                spin.blockSignals(False)

    # ---------------------------- 底部状态栏 ----------------------------
    def _create_status_bar(self):
        self.status_bar = QStatusBar()
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setMaximumWidth(220)
        self.progress_bar.setRange(0, 100)

        self.status_bar.addPermanentWidget(self.progress_bar)
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪 | 可直接生成演示体模，或导入 DICOM / NIfTI 数据")



    # ---------------------------- 通用辅助 ----------------------------
    def _volume_shape(self):
        text = self.volume_res_combo.currentText()
        try:
            parts = [int(v) for v in text.lower().split("x")]
            if len(parts) == 3:
                return tuple(parts)
        except ValueError:
            pass
        return (128, 128, 128)

    def _output_size(self):
        return (int(self.drr_width_spin.value()),
                int(self.drr_height_spin.value()))

    def _drr_detector_params(self):
        if self.drr_auto_spacing_check.isChecked():
            return (None, None,
                    float(self.drr_offset_x_spin.value()),
                    float(self.drr_offset_y_spin.value()))
        return (float(self.drr_pixel_x_spin.value()),
                float(self.drr_pixel_y_spin.value()),
                float(self.drr_offset_x_spin.value()),
                float(self.drr_offset_y_spin.value()))

    def _update_drr_spacing_enabled(self, auto):
        self.drr_pixel_x_spin.setEnabled(not auto)
        self.drr_pixel_y_spin.setEnabled(not auto)

    def _recon_limit(self):
        text = self.recon_res_combo.currentText().lower()
        try:
            return int(text.split("x")[0])
        except ValueError:
            return 128

    @staticmethod
    def _parse_triplet(text, label):
        text = (text or "").strip().lower().replace("，", "x").replace(",", "x")
        text = text.replace("*", "x").replace(" ", "")
        if not text:
            return None
        parts = [part for part in text.split("x") if part]
        if len(parts) != 3:
            raise ValueError("%s 需要 3 个数值（X×Y×Z）" % label)
        return tuple(float(part) for part in parts)

    def _recon_target_grid(self):
        """解析三维输出分辨率/间距，返回内部 (z, y, x) 顺序的参数。"""
        shape_xyz = self._parse_triplet(self.recon_shape_edit.text(), "输出分辨率")
        spacing_xyz = self._parse_triplet(self.recon_spacing_edit.text(), "输出体素间距")
        shape_zyx = None
        spacing_zyx = None
        if shape_xyz is not None:
            shape_zyx = tuple(int(round(v)) for v in shape_xyz[::-1])
            if any(v < 2 for v in shape_zyx):
                raise ValueError("输出分辨率每个方向至少为 2")
        if spacing_xyz is not None:
            if any(v <= 0 for v in spacing_xyz):
                raise ValueError("输出体素间距必须大于 0")
            spacing_zyx = tuple(float(v) for v in spacing_xyz[::-1])
        return shape_zyx, spacing_zyx

    def _prepare_recon_volume(self):
        """按界面设置重采样体数据，返回 (体数据, 间距, 重建体素上限)。"""
        volume, spacing = self._ensure_ct()
        shape, spacing_out = self._recon_target_grid()
        if shape is None and spacing_out is None:
            return volume, spacing, self._recon_limit()
        resampled, new_spacing = resample_volume(volume, spacing,
                                                 shape, spacing_out)
        return resampled, new_spacing, max(resampled.shape)

    def _sync_recon_grid_fields(self):
        if self.current_ct is None:
            return
        nz, ny, nx = self.current_ct.shape
        dz, dy, dx = self.ct_spacing
        self.recon_shape_edit.setText("%dx%dx%d" % (nx, ny, nz))
        self.recon_spacing_edit.setText("%.6gx%.6gx%.6g" % (dx, dy, dz))

    def _mean_energy(self):
        energy, counts = spectrum_curve(self.kv_spin.value(),
                                        self.filter_combo.currentText())
        stats = spectrum_statistics(energy, counts)
        if stats["mean_kev"] <= 0:
            return float(self.kv_spin.value()) * 0.6
        return stats["mean_kev"]

    def _ensure_ct(self):
        if self.current_ct is None:
            shape = self._volume_shape()
            fov_mm = float(self.phantom_size_spin.value())
            self.current_ct, self.ct_spacing = build_demo_volume(
                self.phantom_combo.currentText(), shape, fov_mm, fov_mm
            )
            self.status_bar.showMessage(
                "未导入数据，已自动生成演示体模：%s" % self.phantom_combo.currentText()
            )
            self._add_layer("原始CT数据")
        return self.current_ct, self.ct_spacing

    def _error(self, message):
        self.status_bar.showMessage(message, 10000)
        if os.environ.get("XLAB_NO_DIALOG") != "1":
            QMessageBox.warning(self, "提示", message)

    def _show_qimage(self, image):
        if hasattr(self, "central_tabs"):
            self.central_tabs.setCurrentIndex(1)
        pixmap = QPixmap.fromImage(image)
        if hasattr(self, "view_2d"):
            self.view_2d.clear_measurements()
        self.scene_2d.clear()
        self.scene_2d.addPixmap(pixmap)
        width, height = image.width(), image.height()
        self.scene_2d.setSceneRect(0, 0, width, height)
        self.view_2d.fitInView(self.scene_2d.sceneRect(),
                               Qt.AspectRatioMode.KeepAspectRatio)
        if hasattr(self, "view_2d"):
            QTimer.singleShot(0, self.view_2d.fit_scene)

    def _show_2d_image(self, array, overlay=None):
        gray = np.ascontiguousarray(normalize_to_u8(array))
        mask = None
        if overlay is not None:
            candidate = np.asarray(overlay, dtype=bool)
            if candidate.shape == gray.shape:
                mask = candidate

        if mask is not None:
            rgb = np.dstack([gray, gray, gray])
            rgb[mask] = (255, 60, 60)
            rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
            height, width = rgb.shape[:2]
            image = QImage(rgb.data, width, height, 3 * width,
                           QImage.Format.Format_RGB888).copy()
        else:
            height, width = gray.shape
            image = QImage(gray.data, width, height, width,
                           QImage.Format.Format_Grayscale8).copy()
        self._show_qimage(image)

    def _add_layer(self, name):
        if name in self.layer_items:
            self.layer_items[name].setChecked(True)
            return self.layer_items[name]
        item = QListWidgetItem()
        checkbox = QCheckBox(name)
        checkbox.setChecked(True)
        self.layer_list.addItem(item)
        self.layer_list.setItemWidget(item, checkbox)
        self.layer_items[name] = checkbox
        return checkbox



    # ---------------------------- 数据导入 ----------------------------
    def import_dicom(self, folder=None):
        if isinstance(folder, bool):
            folder = None
        if folder is None:
            folder = QFileDialog.getExistingDirectory(self, "选择DICOM序列文件夹")
        if not folder:
            self.status_bar.showMessage("已取消导入")
            return
        self.status_bar.showMessage("正在加载DICOM: %s" % folder)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            volume, spacing = load_dicom_series(folder)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self._error("DICOM 加载失败：%s" % exc)
            return
        QApplication.restoreOverrideCursor()

        self.current_ct = volume
        self.ct_spacing = spacing
        self.current_drr = None
        self.current_seg2d = None
        self.current_seg3d = None
        self.recon_mesh = None
        self.view_3d.clear_mesh()
        self._add_layer("原始CT数据")
        self.mpr_recon_volume = None
        self.mpr_recon_spacing = None
        self._sync_recon_grid_fields()
        self._update_slice_views(reset=True)
        self.status_bar.showMessage(
            "DICOM 加载完成：%s，尺寸 %s，体素 %.2f×%.2f×%.2f mm"
            % (os.path.basename(folder.rstrip("\\/")), volume.shape,
               spacing[0], spacing[1], spacing[2])
        )

    def import_nifti(self, path=None):
        if isinstance(path, bool):
            path = None
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "选择NIfTI文件", "", "NIfTI (*.nii *.nii.gz)"
            )
        if not path:
            self.status_bar.showMessage("已取消导入")
            return
        try:
            volume, spacing = load_nifti_file(path)
        except Exception as exc:
            self._error("NIfTI 加载失败：%s" % exc)
            return

        self.current_ct = volume
        self.ct_spacing = spacing
        self.current_drr = None
        self.current_seg2d = None
        self.current_seg3d = None
        self.recon_mesh = None
        self.view_3d.clear_mesh()
        self._add_layer("原始CT数据")
        self.mpr_recon_volume = None
        self.mpr_recon_spacing = None
        self._sync_recon_grid_fields()
        self._update_slice_views(reset=True)
        self.status_bar.showMessage(
            "NIfTI 加载完成：%s，尺寸 %s，体素 %.2f×%.2f×%.2f mm"
            % (os.path.basename(path), volume.shape,
               spacing[0], spacing[1], spacing[2])
        )

    # ---------------------------- DRR ----------------------------
    def run_drr(self):
        try:
            volume, spacing = self._ensure_ct()
        except Exception as exc:
            self._error("无法获取CT数据：%s" % exc)
            return

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(10)
        QApplication.processEvents()
        try:
            width, height = self._output_size()
            pixel_x, pixel_y, offset_x, offset_y = self._drr_detector_params()
            detector = None if pixel_x is None else (pixel_x, pixel_y)
            image, pixel_mm = drr_project(
                volume, spacing,
                angle_deg=float(self.angle_spin.value()),
                energy_kev=self._mean_energy(),
                ssd_mm=float(self.ssd_spin.value()),
                sid_mm=float(self.sid_spin.value()),
                out_width=width, out_height=height,
                detector_pixel_mm=detector,
                offset_x_mm=offset_x, offset_y_mm=offset_y,
            )
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self.progress_bar.setVisible(False)
            self._error("DRR 生成失败：%s" % exc)
            return
        QApplication.restoreOverrideCursor()
        self.progress_bar.setValue(100)
        self.progress_bar.setVisible(False)

        self.current_drr = image
        self.drr_pixel_mm = pixel_mm
        self.view_2d.pixel_spacing_mm = pixel_mm
        self.current_seg2d = None
        self._show_2d_image(image)
        self._add_layer("DRR影像")
        self.carm_view.set_detector_image(image)
        self.status_bar.showMessage(
            "DRR 生成完成：%d×%d px，角度 %.1f°，像素 %.3f×%.3f mm，"
            "探测器偏移 (%.1f, %.1f) mm"
            % (width, height, float(self.angle_spin.value()),
               pixel_mm[0], pixel_mm[1], offset_x, offset_y)
        )

    def batch_drr(self, out_dir=None):
        if isinstance(out_dir, bool):
            out_dir = None
        if out_dir is None:
            out_dir = QFileDialog.getExistingDirectory(self, "选择DRR序列输出文件夹")
        if not out_dir:
            self.status_bar.showMessage("已取消批量导出")
            return
        try:
            volume, spacing = self._ensure_ct()
        except Exception as exc:
            self._error("无法获取CT数据：%s" % exc)
            return

        count = int(self.angle_count_spin.value())
        angles = np.linspace(-90.0, 90.0, count)
        width, height = self._output_size()
        pixel_x, pixel_y, offset_x, offset_y = self._drr_detector_params()
        detector = None if pixel_x is None else (pixel_x, pixel_y)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.status_bar.showMessage("正在批量生成 %d 张 DRR..." % count)

        self._batch_thread = AlgorithmThread(
            generate_drr_sequence, volume, spacing, out_dir, angles,
            self._mean_energy(), float(self.ssd_spin.value()),
            float(self.sid_spin.value()), width, height,
            detector, offset_x, offset_y,
        )
        self._batch_thread.progress.connect(self.progress_bar.setValue)
        self._batch_thread.done.connect(self._on_batch_done)
        self._batch_thread.start()

    def _on_batch_done(self, success, message, paths):
        self.progress_bar.setVisible(False)
        if not success:
            self._error("批量DRR失败：%s" % message)
            return
        if paths:
            self._add_layer("DRR角度序列")
            self.status_bar.showMessage(
                "批量DRR完成：共 %d 张，输出目录 %s"
                % (len(paths), os.path.dirname(paths[0])), 10000
            )
            image = QImage(paths[0])
            if not image.isNull():
                self._show_qimage(image)



    # ---------------------------- 模体仿真 ----------------------------
    def generate_phantom(self):
        try:
            shape = self._volume_shape()
            fov_mm = float(self.phantom_size_spin.value())
            volume, spacing = build_demo_volume(
                self.phantom_combo.currentText(), shape, fov_mm, fov_mm
            )
        except Exception as exc:
            self._error("模体生成失败：%s" % exc)
            return

        self.current_ct = volume
        self.ct_spacing = spacing
        self.current_drr = None
        self.current_seg2d = None
        self.current_seg3d = None
        self.recon_mesh = None
        self.view_3d.clear_mesh()
        self.mpr_recon_volume = None
        self.mpr_recon_spacing = None
        self._sync_recon_grid_fields()
        self._update_slice_views(reset=True)
        self._add_layer("数字模体")
        self.status_bar.showMessage(
            "模体生成完成：%s，尺寸 %s，体素 %.2f×%.2f×%.2f mm"
            % (self.phantom_combo.currentText(), volume.shape,
               spacing[0], spacing[1], spacing[2])
        )

    # ---------------------------- 能谱仿真 ----------------------------
    def generate_spectrum(self):
        try:
            energy, counts = spectrum_curve(
                float(self.kv_spin.value()), self.filter_combo.currentText()
            )
        except Exception as exc:
            self._error("能谱计算失败：%s" % exc)
            return

        self.last_spectrum = (energy, counts)
        stats = spectrum_statistics(energy, counts)
        image = plot_curve_image(
            energy, counts,
            title="%.0f kVp / %s" % (float(self.kv_spin.value()),
                                     self.filter_combo.currentText()),
        )
        self._show_qimage(image)
        self._add_layer("能谱曲线")
        self.status_bar.showMessage(
            "能谱计算完成：平均能量 %.1f keV，能量点 %d 个"
            % (stats["mean_kev"], len(energy))
        )

    def run_spectral_drr(self):
        try:
            volume, spacing = self._ensure_ct()
        except Exception as exc:
            self._error("无法获取CT数据：%s" % exc)
            return

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(10)
        QApplication.processEvents()
        try:
            width, height = self._output_size()
            pixel_x, pixel_y, offset_x, offset_y = self._drr_detector_params()
            detector = None if pixel_x is None else (pixel_x, pixel_y)
            image, pixel_mm = spectral_drr(
                volume, spacing,
                float(self.angle_spin.value()),
                float(self.kv_spin.value()),
                self.filter_combo.currentText(),
                float(self.ssd_spin.value()),
                float(self.sid_spin.value()),
                width, height,
                detector_pixel_mm=detector,
                offset_x_mm=offset_x, offset_y_mm=offset_y,
            )
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self.progress_bar.setVisible(False)
            self._error("能谱DRR生成失败：%s" % exc)
            return
        QApplication.restoreOverrideCursor()
        self.progress_bar.setValue(100)
        self.progress_bar.setVisible(False)

        self.current_drr = image
        self.drr_pixel_mm = pixel_mm
        self.view_2d.pixel_spacing_mm = pixel_mm
        self.current_seg2d = None
        self._show_2d_image(image)
        self._add_layer("能谱DRR影像")
        self.carm_view.set_detector_image(image)
        self.status_bar.showMessage(
            "能谱DRR完成：%d×%d px，%.0f kVp / %s，像素 %.3f×%.3f mm"
            % (width, height, float(self.kv_spin.value()),
               self.filter_combo.currentText(), pixel_mm[0], pixel_mm[1])
        )



    # ---------------------------- 骨骼分割 ----------------------------
    def run_bone_seg(self):
        mode = self.seg_mode_combo.currentText()
        method = self.seg_method_combo.currentText()
        note = ""

        if "三维" in mode:
            try:
                volume, spacing = self._ensure_ct()
            except Exception as exc:
                self._error("无法获取CT数据：%s" % exc)
                return
            threshold = float(self.thresh_min.value())
            try:
                mask = volume >= threshold
            except Exception as exc:
                self._error("分割失败：%s" % exc)
                return
            self.current_seg3d = mask
            self._update_slice_views()
            voxel_mm3 = float(np.prod(spacing))
            ratio = float(mask.mean() * 100.0)
            self._add_layer("三维骨骼分割")
            self.status_bar.showMessage(
                "三维分割完成（%s）：阈值 %.0f HU，骨体积 %.1f cm³，占比 %.2f%%%s"
                % (method, threshold, mask.sum() * voxel_mm3 / 1000.0, ratio, note)
            )
            return

        if self.current_drr is None:
            self.run_drr()
            if self.current_drr is None:
                return
        drr = self.current_drr

        try:
            if method == "区域生长":
                mask = region_grow_mask(drr)  # 默认从最亮像素（骨）开始生长
                threshold = float(np.min(drr[mask])) if mask.any() else 0.0
                note = "（种子点取最亮像素，即骨）"
            else:
                if method in ("深度学习模型", "手动勾画"):
                    note = "（当前未配置模型/交互画笔，已回退到 Otsu 阈值分割）"
                # 先区分空气与人体，再在人体范围内区分软组织与骨
                body_threshold = otsu_threshold(drr)
                body = drr > body_threshold
                if int(body.sum()) < 16:
                    body = np.ones_like(drr, dtype=bool)
                threshold = otsu_threshold(drr, sample_mask=body)
                mask = body & (drr >= threshold)
        except Exception as exc:
            self._error("分割失败：%s" % exc)
            return

        self.current_seg2d = mask
        self._show_2d_image(drr, overlay=mask)
        self._add_layer("骨骼分割结果")
        self.status_bar.showMessage(
            "二维分割完成（%s）：阈值 %.3f，骨像素占比 %.2f%%%s"
            % (method, threshold, float(mask.mean() * 100.0), note)
        )

    def refine_segment(self):
        if self.current_seg3d is not None:
            try:
                refined = refine_mask(self.current_seg3d, min_size=64,
                                      fill_holes=False)
            except Exception as exc:
                self._error("后处理失败：%s" % exc)
                return
            self.current_seg3d = refined
            self._update_slice_views()
            self.status_bar.showMessage(
                "三维分割后处理完成：剩余骨体积 %.1f cm³"
                % (float(refined.sum()) * float(np.prod(self.ct_spacing)) / 1000.0)
            )
            return

        if self.current_seg2d is None:
            self._error("没有可后处理的分割结果，请先执行骨骼分割")
            return
        try:
            refined = refine_mask(self.current_seg2d, min_size=24)
        except Exception as exc:
            self._error("后处理失败：%s" % exc)
            return
        self.current_seg2d = refined
        self._show_2d_image(self.current_drr, overlay=refined)
        self.status_bar.showMessage(
            "二维分割后处理完成：骨像素占比 %.2f%%"
            % float(refined.mean() * 100.0)
        )

    # ---------------------------- 三维重建 ----------------------------
    def run_3d_recon(self):
        try:
            volume, spacing, recon_limit = self._prepare_recon_volume()
        except Exception as exc:
            self._error("三维输出参数错误：%s" % exc)
            return

        iso = float(self.recon_thresh.value())
        self.mpr_recon_volume = volume
        self.mpr_recon_spacing = spacing
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(20)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            if "MIP" in self.recon_method.currentText():
                self._show_mip(volume)
                self.progress_bar.setValue(100)
                self.progress_bar.setVisible(False)
                QApplication.restoreOverrideCursor()
                self._add_layer("三维MIP影像")
                self.status_bar.showMessage("体绘制 MIP 完成：沿前后方向取最大密度投影")
                return

            verts, faces, normals = marching_cubes_mesh(
                volume, spacing, iso,
                max_dim=recon_limit,
                smooth=bool(self.smooth_check.isChecked()),
            )
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self.progress_bar.setVisible(False)
            self._error("三维重建失败：%s" % exc)
            return
        QApplication.restoreOverrideCursor()

        self.progress_bar.setValue(80)
        self.progress_bar.setVisible(False)
        self.recon_mesh = (verts, faces, normals)
        self.view_3d.set_mesh(verts, faces, normals)
        self.central_tabs.setCurrentIndex(0)
        if (hasattr(self, "mpr_use_recon_check")
                and self.mpr_use_recon_check.isChecked()):
            self._update_slice_views(reset=True)
        self._add_layer("三维重建模型")
        self.status_bar.showMessage(
            "三维重建完成：%d 个三角面，等值面 %.0f HU，"
            "网格 %d×%d×%d，体素 %.2f×%.2f×%.2f mm"
            "（鼠标左键拖动旋转，滚轮缩放）"
            % (len(faces), iso,
               volume.shape[2], volume.shape[1], volume.shape[0],
               spacing[2], spacing[1], spacing[0])
        )

    def _show_mip(self, volume):
        projection = np.asarray(volume, dtype=np.float32).max(axis=1)
        self._show_2d_image(projection[::-1])



    # ---------------------------- 导出 ----------------------------
    def export_result(self, path=None):
        if isinstance(path, bool):
            path = None
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self, "导出结果", "",
                "PNG图像 (*.png);;STL模型 (*.stl);;NIfTI (*.nii);;DICOM (*.dcm)"
            )
        if not path:
            self.status_bar.showMessage("已取消导出")
            return

        suffix = os.path.splitext(path)[1].lower()
        try:
            if suffix == ".png":
                if self.current_seg2d is not None and self.current_drr is not None:
                    gray = normalize_to_u8(self.current_drr)
                    rgb = np.dstack([gray, gray, gray])
                    rgb[self.current_seg2d] = (255, 60, 60)
                    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
                    height, width = rgb.shape[:2]
                    image = QImage(rgb.data, width, height, 3 * width,
                                   QImage.Format.Format_RGB888).copy()
                    ok = image.save(path)
                elif self.current_drr is not None:
                    ok = save_array_png(path, self.current_drr)
                elif self.current_ct is not None:
                    ok = save_array_png(path, self.current_ct[self.current_ct.shape[0] // 2])
                else:
                    raise RuntimeError("当前没有可导出的图像")
                if not ok:
                    raise RuntimeError("PNG 写入失败")
            elif suffix == ".stl":
                if self.recon_mesh is None:
                    volume, spacing, limit = self._prepare_recon_volume()
                    verts, faces, normals = marching_cubes_mesh(
                        volume, spacing, float(self.recon_thresh.value()),
                        max_dim=limit,
                        smooth=bool(self.smooth_check.isChecked()),
                    )
                    self.recon_mesh = (verts, faces, normals)
                write_binary_stl(path, self.recon_mesh[0], self.recon_mesh[1])
            elif suffix == ".nii":
                volume, spacing = self._ensure_ct()
                save_nifti_file(path, volume, spacing)
            elif suffix == ".dcm":
                if self.current_drr is not None:
                    save_dicom_image(path, self.current_drr)
                else:
                    volume, _ = self._ensure_ct()
                    save_dicom_image(path, volume[volume.shape[0] // 2])
            else:
                raise RuntimeError("不支持的导出格式：%s" % suffix)
        except Exception as exc:
            self._error("导出失败：%s" % exc)
            return
        self.status_bar.showMessage("已导出至：%s" % path, 10000)

    def batch_export_drr(self):
        self.batch_drr()

    # ---------------------------- 视图与工具 ----------------------------
    def reset_2d_view(self):
        self.central_tabs.setCurrentIndex(1)
        self.view_2d.fitInView(self.scene_2d.sceneRect(),
                               Qt.AspectRatioMode.KeepAspectRatio)

    def reset_3d_view(self):
        self.central_tabs.setCurrentIndex(0)
        if self.view_3d.mesh is not None:
            self.view_3d.azimuth = 30.0
            self.view_3d.elevation = 15.0
            self.view_3d.zoom = 1.0
            self.view_3d.render()
        self.view_3d.fitInView(self.view_3d.scene().sceneRect(),
                               Qt.AspectRatioMode.KeepAspectRatio)

    def set_four_view(self):
        self.left_dock.setVisible(True)
        self.right_dock.setVisible(True)
        self.central_tabs.setCurrentIndex(0)
        for view in self.slice_views + (self.view_3d,):
            view.setVisible(True)
        self.viewer_splitter.setSizes([400, 400])
        self._viewer_top_splitter.setSizes([400, 400])
        self._viewer_bottom_splitter.setSizes([400, 400])
        self.status_bar.showMessage(
            "已切换为四视图布局（横断面 / 冠状面 / 矢状面 / 三维），"
            "拖动分隔条可调整每个视图大小"
        )

    def set_single_view(self):
        self.left_dock.setVisible(False)
        self.right_dock.setVisible(False)
        self.central_tabs.setCurrentIndex(0)
        for view in self.slice_views:
            view.setVisible(False)
        self.view_3d.setVisible(True)
        self.status_bar.showMessage(
            "已只显示三维视图，可通过“四视图布局”恢复三视图"
        )

    def enable_measure(self):
        self.measure_enabled = not self.measure_enabled
        self.view_2d.set_measure_enabled(self.measure_enabled)
        if self.measure_enabled:
            spacing_x, spacing_y = self.view_2d.spacing_xy()
            self.status_bar.showMessage(
                "测量模式已开启：点击两点测量（像素 %.3f×%.3f mm）"
                % (spacing_x, spacing_y)
            )
        else:
            self.view_2d.clear_measurements()
            self.status_bar.showMessage("测量模式已关闭")

    def _collect_params(self):
        return {
            "ssd": self.ssd_spin.value(),
            "sid": self.sid_spin.value(),
            "angle": self.angle_spin.value(),
            "drr_width": self.drr_width_spin.value(),
            "drr_height": self.drr_height_spin.value(),
            "drr_pixel_x": self.drr_pixel_x_spin.value(),
            "drr_pixel_y": self.drr_pixel_y_spin.value(),
            "drr_offset_x": self.drr_offset_x_spin.value(),
            "drr_offset_y": self.drr_offset_y_spin.value(),
            "drr_auto_spacing": self.drr_auto_spacing_check.isChecked(),
            "angle_count": self.angle_count_spin.value(),
            "phantom": self.phantom_combo.currentText(),
            "phantom_size": self.phantom_size_spin.value(),
            "volume_res": self.volume_res_combo.currentText(),
            "kvp": self.kv_spin.value(),
            "filtration": self.filter_combo.currentText(),
            "seg_mode": self.seg_mode_combo.currentText(),
            "seg_method": self.seg_method_combo.currentText(),
            "seg_threshold": self.thresh_min.value(),
            "recon_method": self.recon_method.currentText(),
            "recon_threshold": self.recon_thresh.value(),
            "recon_res": self.recon_res_combo.currentText(),
            "recon_shape": self.recon_shape_edit.text(),
            "recon_spacing": self.recon_spacing_edit.text(),
            "mpr_window": self.mpr_window_spin.value(),
            "mpr_level": self.mpr_level_spin.value(),
            "oblique_rx": self.oblique_rx_slider.value(),
            "oblique_ry": self.oblique_ry_slider.value(),
            "oblique_rz": self.oblique_rz_slider.value(),
            "oblique_offset": self.oblique_offset_slider.value(),
            "smooth": self.smooth_check.isChecked(),
        }



    def _apply_params(self, params):
        pairs = (
            (self.ssd_spin, "ssd", float),
            (self.sid_spin, "sid", float),
            (self.angle_spin, "angle", float),
            (self.drr_width_spin, "drr_width", int),
            (self.drr_height_spin, "drr_height", int),
            (self.drr_pixel_x_spin, "drr_pixel_x", float),
            (self.drr_pixel_y_spin, "drr_pixel_y", float),
            (self.drr_offset_x_spin, "drr_offset_x", float),
            (self.drr_offset_y_spin, "drr_offset_y", float),
            (self.angle_count_spin, "angle_count", int),
            (self.phantom_size_spin, "phantom_size", float),
            (self.kv_spin, "kvp", float),
            (self.thresh_min, "seg_threshold", float),
            (self.recon_thresh, "recon_threshold", float),
            (self.mpr_window_spin, "mpr_window", int),
            (self.mpr_level_spin, "mpr_level", int),
            (self.oblique_rx_slider, "oblique_rx", int),
            (self.oblique_ry_slider, "oblique_ry", int),
            (self.oblique_rz_slider, "oblique_rz", int),
            (self.oblique_offset_slider, "oblique_offset", int),
        )
        for widget, key, caster in pairs:
            if key in params:
                widget.setValue(caster(params[key]))
        combos = (
            (self.phantom_combo, "phantom"),
            (self.volume_res_combo, "volume_res"),
            (self.filter_combo, "filtration"),
            (self.seg_mode_combo, "seg_mode"),
            (self.seg_method_combo, "seg_method"),
            (self.recon_method, "recon_method"),
            (self.recon_res_combo, "recon_res"),
        )
        for widget, key in combos:
            if key in params:
                widget.setCurrentText(str(params[key]))
        edits = (
            (self.recon_shape_edit, "recon_shape"),
            (self.recon_spacing_edit, "recon_spacing"),
        )
        for widget, key in edits:
            if key in params:
                widget.setText(str(params[key]))
        if "smooth" in params:
            self.smooth_check.setChecked(bool(params["smooth"]))
        if "drr_auto_spacing" in params:
            self.drr_auto_spacing_check.setChecked(bool(params["drr_auto_spacing"]))

    def manage_presets(self):
        box = QMessageBox(self)
        box.setWindowTitle("参数预设")
        box.setText("保存当前参数，还是加载已有预设？")
        save_button = box.addButton("保存", QMessageBox.ButtonRole.AcceptRole)
        load_button = box.addButton("加载", QMessageBox.ButtonRole.ActionRole)
        box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()

        if clicked is save_button:
            path, _ = QFileDialog.getSaveFileName(
                self, "保存参数预设", self.presets_path, "JSON (*.json)"
            )
            if not path:
                return
            try:
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(self._collect_params(), handle,
                              ensure_ascii=False, indent=2)
            except Exception as exc:
                self._error("保存预设失败：%s" % exc)
                return
            self.status_bar.showMessage("参数预设已保存：%s" % path)
        elif clicked is load_button:
            path, _ = QFileDialog.getOpenFileName(
                self, "加载参数预设", self.presets_path, "JSON (*.json)"
            )
            if not path:
                return
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    self._apply_params(json.load(handle))
            except Exception as exc:
                self._error("加载预设失败：%s" % exc)
                return
            self.status_bar.showMessage("参数预设已加载：%s" % path)

    def closeEvent(self, event):
        if self._batch_thread is not None and self._batch_thread.isRunning():
            self._batch_thread.wait(2000)
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MedSimMainWindow()
    window.show()
    sys.exit(app.exec())

