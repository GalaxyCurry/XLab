# -*- coding: utf-8 -*-
"""数字体模生成。"""
import numpy as np

from .constants import HU_AIR, HU_CSF, HU_SOFT, HU_BONE, _SHEPP_LOGAN_3D


# ============================ 数字体模 ============================
_PHANTOM_DEFAULTS = {
    "diameter_x_mm": 160.0,   # 左右径
    "diameter_y_mm": 140.0,   # 前后径
    "height_mm": 180.0,       # 头脚高度
    "rotation_deg": 0.0,      # 绕 z 轴旋转
    "feature_mm": 30.0,       # 内部结构/插入物/股骨头尺寸
    "bone_hu": HU_BONE,
    "soft_hu": HU_SOFT,
}


def _phantom_settings(params=None, fov_mm=200.0, diameter_mm=None):
    settings = dict(_PHANTOM_DEFAULTS)
    if diameter_mm is not None:
        settings["diameter_x_mm"] = float(diameter_mm)
        settings["diameter_y_mm"] = float(diameter_mm)
        settings["height_mm"] = float(fov_mm)
    if params:
        for key, value in params.items():
            if key in settings and value is not None:
                settings[key] = float(value)
    settings["diameter_x_mm"] = max(float(settings["diameter_x_mm"]), 2.0)
    settings["diameter_y_mm"] = max(float(settings["diameter_y_mm"]), 2.0)
    settings["height_mm"] = max(float(settings["height_mm"]), 2.0)
    settings["feature_mm"] = max(float(settings["feature_mm"]), 1.0)
    return settings


def build_shepp_logan_volume(shape=(128, 128, 128), fov_mm=200.0, params=None):
    """生成三维 Shepp-Logan 体模并映射为 CT 值（HU）。

    params 可自定义 X/Y 径、高度、旋转角、内部结构尺寸以及骨/软组织 HU。
    未给 params 时沿用标准比例（头部 X 径 0.69·FOV、Y 径 0.92·FOV、高 0.90·FOV）。
    """
    nz, ny, nx = shape
    if params is None:
        settings = _phantom_settings(params=None, fov_mm=fov_mm)
        diameter_x = 0.69 * float(fov_mm)
        diameter_y = 0.92 * float(fov_mm)
        height = 0.90 * float(fov_mm)
        rotation_deg = 0.0
    else:
        settings = _phantom_settings(params, fov_mm=fov_mm)
        diameter_x = settings["diameter_x_mm"]
        diameter_y = settings["diameter_y_mm"]
        height = settings["height_mm"]
        rotation_deg = settings["rotation_deg"]
    bone_hu = settings["bone_hu"]
    soft_hu = settings["soft_hu"]

    zz, yy, xx = np.meshgrid(
        np.linspace(-fov_mm / 2.0, fov_mm / 2.0, nz),
        np.linspace(-fov_mm / 2.0, fov_mm / 2.0, ny),
        np.linspace(-fov_mm / 2.0, fov_mm / 2.0, nx),
        indexing="ij",
    )
    angle = np.deg2rad(rotation_deg)
    xr = np.cos(angle) * xx + np.sin(angle) * yy
    yr = -np.sin(angle) * xx + np.cos(angle) * yy

    # 标准 Shepp-Logan 椭球相对头部 0.69/0.92/0.90 的比例，映射到用户直径
    sx = (diameter_x / 2.0) / 0.69
    sy = (diameter_y / 2.0) / 0.92
    sz = (height / 2.0) / 0.90

    total = np.zeros(shape, dtype=np.float32)
    head = None
    for index, (amp, a, b, c, x0, y0, z0, alpha) in enumerate(_SHEPP_LOGAN_3D):
        ca = np.cos(np.deg2rad(alpha))
        sa = np.sin(np.deg2rad(alpha))
        xc = x0 * sx
        yc = y0 * sy
        x_rel = ca * (xr - xc) + sa * (yr - yc)
        y_rel = -sa * (xr - xc) + ca * (yr - yc)
        inside = ((x_rel / (a * sx)) ** 2
                  + (y_rel / (b * sy)) ** 2
                  + ((zz - z0 * sz) / (c * sz)) ** 2) <= 1.0
        total += amp * inside.astype(np.float32)
        if index == 0:
            head = inside

    hu = np.full(shape, HU_AIR, dtype=np.float32)
    hu[head] = soft_hu
    hu[head & (total < 0.06)] = HU_CSF
    hu[head & (total >= 0.55)] = bone_hu
    spacing = (fov_mm / nz, fov_mm / ny, fov_mm / nx)
    return hu, spacing


def build_demo_volume(kind="shepp", shape=(128, 128, 128), fov_mm=200.0,
                      diameter_mm=None, params=None):
    """根据界面选择的模体类型和自定义参数生成 CT 体数据。"""
    if "Shepp" in kind:
        return build_shepp_logan_volume(shape, fov_mm, params=params)

    nz, ny, nx = shape
    settings = _phantom_settings(params, fov_mm=fov_mm, diameter_mm=diameter_mm)
    dxm, dym, dzm = (settings["diameter_x_mm"], settings["diameter_y_mm"],
                     settings["height_mm"])
    rotation = np.deg2rad(settings["rotation_deg"])
    feature = settings["feature_mm"]
    bone_hu = settings["bone_hu"]
    soft_hu = settings["soft_hu"]

    zz, yy, xx = np.meshgrid(
        np.linspace(-fov_mm / 2.0, fov_mm / 2.0, nz),
        np.linspace(-fov_mm / 2.0, fov_mm / 2.0, ny),
        np.linspace(-fov_mm / 2.0, fov_mm / 2.0, nx),
        indexing="ij",
    )
    xr = np.cos(rotation) * xx + np.sin(rotation) * yy
    yr = -np.sin(rotation) * xx + np.cos(rotation) * yy
    body = ((xr / (dxm / 2.0)) ** 2
            + (yr / (dym / 2.0)) ** 2
            + (zz / (dzm / 2.0)) ** 2) <= 1.0
    hu = np.full(shape, HU_AIR, dtype=np.float32)

    if "骨盆" in kind:
        hu[body] = soft_hu
        # 两侧髂骨：大椭球
        for cx in (-0.28 * dxm, 0.28 * dxm):
            bone = (((xr - cx) / (0.24 * dxm)) ** 2
                    + (yr / (0.20 * dym)) ** 2
                    + (zz / (0.30 * dzm)) ** 2) <= 1.0
            hu[bone & body] = bone_hu
        # 股骨头 + 股骨颈（尺寸由 feature_mm 控制）
        for cx in (-0.18 * dxm, 0.18 * dxm):
            head_radius = feature / 2.0
            head = (((xr - cx) / head_radius) ** 2
                    + ((yr + 0.15 * dym) / head_radius) ** 2
                    + ((zz - 0.25 * dzm) / (1.2 * head_radius)) ** 2) <= 1.0
            hu[head & body] = bone_hu * 0.9
        # 骶骨
        sacrum = ((xr / (0.08 * dxm)) ** 2
                  + (yr / (0.10 * dym)) ** 2
                  + ((zz + 0.10 * dzm) / (0.18 * dzm)) ** 2) <= 1.0
        hu[sacrum & body] = bone_hu * 0.85
    elif "Catphan" in kind:
        hu[body] = 0.0  # 水等效
        insert_radius = feature / 2.0
        for i, value in enumerate((-800, -200, 0, 100, 400, 900)):
            ang = 2.0 * np.pi * i / 6.0
            cx = 0.28 * dxm * np.cos(ang)
            cy = 0.28 * dym * np.sin(ang)
            insert = (((xr - cx) / insert_radius) ** 2
                      + ((yr - cy) / insert_radius) ** 2
                      + (zz / (0.25 * dzm)) ** 2) <= 1.0
            hu[body & insert] = value
        # 中心线对模块
        pair_radius = max(feature / 8.0, 1.0)
        pairs = (((xr / (0.10 * dxm)) ** 2
                  + ((yr - 0.020 * dym) / pair_radius) ** 2
                  + (zz / (0.25 * dzm)) ** 2) <= 1.0)
        hu[body & pairs] = bone_hu
    elif "均匀" in kind:
        hu[body] = 0.0
        rod = (np.hypot(xr, yr) <= feature / 2.0) & (np.abs(zz) <= 0.35 * dzm)
        hu[body & rod] = bone_hu * 0.8
    else:
        hu[body] = 0.0
        core = ((np.hypot(xr, yr) <= feature / 2.0)
                & (np.abs(zz) <= 0.25 * dzm))
        hu[body & core] = bone_hu

    spacing = (fov_mm / nz, fov_mm / ny, fov_mm / nx)
    return hu, spacing



