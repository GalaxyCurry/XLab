# -*- coding: utf-8 -*-
"""X 射线能谱、附加滤过与能谱 DRR。"""
import numpy as np

from .deps import SPEKPY_AVAILABLE, spekpy
from .drr import drr_project


_FILTER_SPECS = {
    "Al": {"label": "铝", "spek": "Al", "density": 2.70,
           "mu60": 0.0764, "power": 2.7},
    "Cu": {"label": "铜", "spek": "Cu", "density": 8.96,
           "mu60": 0.431, "power": 2.8},
    "Sn": {"label": "锡", "spek": "Sn", "density": 7.31,
           "mu60": 0.780, "power": 2.8},
    "Pb": {"label": "铅", "spek": "Pb", "density": 11.35,
           "mu60": 5.700, "power": 2.9},
    "Ti": {"label": "钛", "spek": "Ti", "density": 4.51,
           "mu60": 0.111, "power": 2.7},
    "Fe": {"label": "铁", "spek": "Fe", "density": 7.87,
           "mu60": 0.346, "power": 2.8},
    "W": {"label": "钨", "spek": "W", "density": 19.30,
           "mu60": 8.50, "power": 2.9},
    "Water": {"label": "水", "spek": "Water, Liquid", "density": 1.00,
              "mu60": 0.0206, "power": 2.7},
    "PMMA": {"label": "PMMA",
             "spek": "Polymethyl Methacrylate (Lucite Perspex or Plexiglas)",
             "density": 1.19, "mu60": 0.0238, "power": 2.7},
    "Bone": {"label": "骨", "spek": "Bone, Cortical (ICRP)", "density": 1.85,
             "mu60": 0.0520, "power": 2.8},
}

# 界面显示名 -> 材料代码；"无滤过" 表示不加附加滤过
_FILTER_MATERIALS = {
    "无滤过": None,
    "铝 Al": "Al",
    "铜 Cu": "Cu",
    "锡 Sn": "Sn",
    "铅 Pb": "Pb",
    "钛 Ti": "Ti",
    "铁 Fe": "Fe",
    "钨 W": "W",
    "水 Water": "Water",
    "PMMA": "PMMA",
    "骨 Bone": "Bone",
}

# 兼容旧接口的预设滤过
_FILTERS = {
    "无滤过": [],
    "铝滤过 1mm": [("Al", 1.0)],
    "铜滤过 0.5mm": [("Cu", 0.5)],
    "铝+铜复合滤过": [("Al", 1.0), ("Cu", 0.5)],
}


def _filter_layers(filter_name=None, material=None, thickness_mm=None):
    """把界面选择转换为 [(材料代码, 厚度 mm), ...]，厚度<=0 时忽略。"""
    if material is not None:
        code = _FILTER_MATERIALS.get(str(material), str(material))
        if code is None:
            return []
        try:
            thickness = float(thickness_mm)
        except (TypeError, ValueError):
            thickness = 0.0
        if thickness <= 0.0:
            return []
        return [(str(code), thickness)]
    if filter_name in _FILTERS:
        return [(str(code), float(thickness))
                for code, thickness in _FILTERS[filter_name]
                if float(thickness) > 0.0]
    return []


def _filter_mu_mm(code, energy_kev):
    """材料线性衰减系数近似（1/mm），60 keV 基准 + 幂律能量依赖。"""
    spec = _FILTER_SPECS.get(code)
    if spec is None:
        return np.zeros_like(np.asarray(energy_kev, dtype=np.float64))
    energy = np.maximum(np.asarray(energy_kev, dtype=np.float64), 1.0)
    return float(spec["mu60"]) * (60.0 / energy) ** float(spec["power"])


def _analytic_spectrum(kvp=80.0, filter_name=None, n=240, layers=None):
    """spekpy 不可用时的解析近似能谱（Kramers + 指数滤过）。"""
    e0 = float(kvp)
    energy = np.linspace(5.0, e0, n)
    counts = np.clip(e0 - energy, 0.0, None) * (energy / max(e0, 1.0))
    # 管壳固有 2.5 mm Al 滤过
    counts = counts * np.exp(-_filter_mu_mm("Al", energy) * 2.5)
    if layers is None:
        layers = _filter_layers(filter_name=filter_name)
    for code, thickness in layers:
        counts = counts * np.exp(-_filter_mu_mm(code, energy) * float(thickness))
    return energy.astype(np.float32), counts.astype(np.float32)


def spectrum_curve(kvp=80.0, filter_name=None, filter_material=None,
                   filter_thickness_mm=None, filters=None):
    """返回 (能量 keV 数组, 光子数数组)。优先使用 spekpy。

    任何球管都有约 2.5 mm Al 的固有滤过，界面选择的附加滤过在此基础上叠加。
    filter_material 为界面材料显示名，filter_thickness_mm 为厚度（mm）；
    旧接口 filter_name 仍兼容。
    """
    if filters is None:
        filters = _filter_layers(filter_name=filter_name,
                                 material=filter_material,
                                 thickness_mm=filter_thickness_mm)
    if SPEKPY_AVAILABLE:
        try:
            spek = spekpy.Spek(kvp=float(kvp), mas=10.0)
            spek.filter("Al", 2.5)  # 管壳固有滤过
            for code, thickness in filters:
                spec = _FILTER_SPECS.get(code)
                spek_name = None if spec is None else spec.get("spek")
                if spek_name and float(thickness) > 0.0:
                    spek.filter(spek_name, float(thickness))
            energy, counts = spek.get_spectrum()
            energy = np.asarray(energy, dtype=np.float32)
            counts = np.asarray(counts, dtype=np.float32)
            if energy.size > 1:
                return energy, counts
        except Exception:
            pass
    return _analytic_spectrum(kvp, n=240, layers=filters)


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
                 detector_pixel_mm=None, offset_x_mm=0.0, offset_y_mm=0.0,
                 filter_material=None, filter_thickness_mm=None,
                 detector_rx=0.0, detector_ry=0.0, detector_rz=0.0):
    """按能谱分带加权，模拟多能（束硬化）DRR。

    返回 (线积分图像, (spacing_x, spacing_y))。
    """
    energy, counts = spectrum_curve(
        kvp, filter_name=filter_name, filter_material=filter_material,
        filter_thickness_mm=filter_thickness_mm,
    )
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
            detector_rx=detector_rx, detector_ry=detector_ry,
            detector_rz=detector_rz,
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
            detector_rx=detector_rx, detector_ry=detector_ry,
            detector_rz=detector_rz,
        )
        return image, pixel_spacing

    signal /= total_weight
    image = -np.log(np.clip(signal, 1e-12, None)).astype(np.float32)
    return image, pixel_spacing



