# -*- coding: utf-8 -*-
"""DRR 投影、物理旋转与批量角度序列。"""
import os

import numpy as np

from .deps import SCIPY_AVAILABLE, ndi
from .utils import rotation_about_axis, rotation_from_euler
from .fileio import save_array_png
from .accel import accelerator


# ============================ DRR 投影 ============================
def hu_to_mu(hu, energy_kev=60.0):
    """把 HU 映射为线性衰减系数（1/mm）的简化两物质模型。"""
    energy = max(float(energy_kev), 20.0)
    mu_water = 0.0206 * (60.0 / energy) ** 2.7
    density = np.clip(1.0 + np.asarray(hu, dtype=np.float32) / 1000.0, 0.0, 4.0)
    return density * mu_water


def rotate_volume_physical(volume, spacing, rotation_world):
    """把体数据绕几何中心按世界坐标旋转矩阵 rotation_world 旋转。

    rotation_world 的轴顺序为 (x, y, z)，内部体数据为 (z, y, x)；使用物理
    间距做仿射采样，各向异性体素也不会产生额外形变。
    """
    if not SCIPY_AVAILABLE:
        raise RuntimeError("探测器旋转需要 scipy（pip install scipy）")
    vol = np.asarray(volume, dtype=np.float32)
    dz, dy, dx = (float(v) for v in spacing)
    permutation = np.array([[0.0, 0.0, 1.0],
                            [0.0, 1.0, 0.0],
                            [1.0, 0.0, 0.0]])
    rotation_array = permutation @ np.asarray(rotation_world, dtype=np.float64) @ permutation
    scale = np.diag([dz, dy, dx])
    inv_scale = np.diag([1.0 / dz, 1.0 / dy, 1.0 / dx])
    matrix = inv_scale @ rotation_array.T @ scale
    center = (np.array(vol.shape, dtype=np.float64) - 1.0) / 2.0
    offset = center - matrix @ center
    rotated = ndi.affine_transform(
        vol, matrix, offset=offset, output_shape=vol.shape,
        order=1, mode="constant", cval=0.0, prefilter=True,
    )
    return np.asarray(rotated, dtype=np.float32)


def _drr_project_python(volume, spacing, angle_deg=0.0, energy_kev=60.0, ssd_mm=1000.0,
                        sid_mm=1500.0, out_size=512, noise=0.0,
                        out_width=None, out_height=None, detector_pixel_mm=None,
                        offset_x_mm=0.0, offset_y_mm=0.0,
                        detector_rx=0.0, detector_ry=0.0, detector_rz=0.0):
    """平行束 DRR 投影，支持自定义输出分辨率、探测器像素间距、偏移与姿态。

    返回 (线积分图像, (spacing_x, spacing_y))：数值越大表示射线穿过的衰减物质
    越多（骨为亮），与常规 DRR / X 光片的显示习惯一致；spacing 为探测器像素间距（mm）。

    探测器采样规则：
      - detector_pixel_mm 为空时，整幅投影铺满输出，像素间距由视场/分辨率反推；
      - 给出 detector_pixel_mm 时，按该间距在探测器平面上采样，并按 SID/SSD 放大；
      - offset_x_mm / offset_y_mm 表示探测器中心相对中心射线的偏移（mm）；
      - detector_rx / detector_ry / detector_rz 为探测器绕 X/Y/Z 轴的姿态角（度）。

    体数据方向约定为 (z, y, x)：z 为头脚方向，x 为左右方向，y 为前后方向。
    机架绕 z 轴旋转 angle_deg，再叠加探测器姿态，沿 y 方向积分得到 (z, x) 投影图。
    """
    vol = np.asarray(volume, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError("DRR 需要三维体数据")
    dz, dy, dx = (float(v) for v in spacing)

    mu = hu_to_mu(vol, energy_kev)
    rx, ry, rz = float(detector_rx), float(detector_ry), float(detector_rz)
    if abs(rx) < 1e-6 and abs(ry) < 1e-6 and abs(rz) < 1e-6:
        if abs(float(angle_deg)) > 1e-6:
            if not SCIPY_AVAILABLE:
                raise RuntimeError("旋转投影需要 scipy（pip install scipy）")
            mu = ndi.rotate(mu, float(angle_deg), axes=(1, 2), reshape=False,
                            order=1, mode="constant", cval=0.0)
    elif (abs(float(angle_deg)) > 1e-6 or abs(rx) > 1e-6
          or abs(ry) > 1e-6 or abs(rz) > 1e-6):
        if not SCIPY_AVAILABLE:
            raise RuntimeError("旋转投影需要 scipy（pip install scipy）")
        gantry = rotation_about_axis((0.0, 0.0, 1.0), float(angle_deg))
        detector = rotation_from_euler((rx, ry, rz))
        mu = rotate_volume_physical(mu, (dz, dy, dx), gantry @ detector)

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


def drr_project(volume, spacing, angle_deg=0.0, energy_kev=60.0, ssd_mm=1000.0,
                sid_mm=1500.0, out_size=512, noise=0.0,
                out_width=None, out_height=None, detector_pixel_mm=None,
                offset_x_mm=0.0, offset_y_mm=0.0,
                detector_rx=0.0, detector_ry=0.0, detector_rz=0.0,
                use_native=True):
    """DRR 投影统一入口；如果注册了原生加速实现则优先调用。"""
    native = accelerator.get("drr_project") if use_native else None
    if native is not None:
        return native(
            volume, spacing, angle_deg=angle_deg, energy_kev=energy_kev,
            ssd_mm=ssd_mm, sid_mm=sid_mm, out_size=out_size, noise=noise,
            out_width=out_width, out_height=out_height,
            detector_pixel_mm=detector_pixel_mm,
            offset_x_mm=offset_x_mm, offset_y_mm=offset_y_mm,
            detector_rx=detector_rx, detector_ry=detector_ry,
            detector_rz=detector_rz,
        )
    return _drr_project_python(
        volume, spacing, angle_deg=angle_deg, energy_kev=energy_kev,
        ssd_mm=ssd_mm, sid_mm=sid_mm, out_size=out_size, noise=noise,
        out_width=out_width, out_height=out_height,
        detector_pixel_mm=detector_pixel_mm,
        offset_x_mm=offset_x_mm, offset_y_mm=offset_y_mm,
        detector_rx=detector_rx, detector_ry=detector_ry,
        detector_rz=detector_rz,
    )


def generate_drr_sequence(volume, spacing, out_dir, angles, energy_kev,
                          ssd_mm, sid_mm, out_width, out_height,
                          detector_pixel_mm, offset_x_mm, offset_y_mm,
                          detector_rx=0.0, detector_ry=0.0, detector_rz=0.0,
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
                               offset_y_mm=float(offset_y_mm),
                               detector_rx=float(detector_rx),
                               detector_ry=float(detector_ry),
                               detector_rz=float(detector_rz))
        path = os.path.join(
            out_dir, "drr_%03d_%+06.1fdeg.png" % (index, float(angle))
        )
        if not save_array_png(path, image):
            raise RuntimeError("PNG 写入失败：%s" % path)
        paths.append(path)
        if progress_cb is not None:
            progress_cb(int((index + 1) * 100.0 / total))
    return paths



