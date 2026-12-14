# -*- coding: utf-8 -*-
"""三维锥形束 FDK 重建接口。

当前只定义稳定的参数对象和调用入口，不实现 FDK/MAR/降噪算法。
后续可以：
  - 在 Python 中实现重建函数并注册到 accelerator；
  - 或用 ctypes 包装 C++ 动态库后注册到 accelerator。

调用方（界面）只依赖 FDKConfig 和 fdk_reconstruct，算法实现可以独立替换。
"""
from dataclasses import dataclass, field
from typing import Any, Optional

from .accel import accelerator
from .denoising import DENOISE_METHODS

FDK_FILTER_KERNELS = (
    "Ram-Lak",
    "Shepp-Logan",
    "Hamming",
    "Hann",
    "Cosine",
    "Butterworth",
)
FDK_SCAN_MODES = ("短扫描", "环扫描（全 360°）")
FDK_POSTPROCESS_METHODS = ("关闭",) + tuple(DENOISE_METHODS)
FDK_MAR_METHODS = (
    "关闭",
    "阈值金属校正",
    "插值校正",
)


@dataclass
class FDKConfig:
    """FDK 锥形束重建参数。"""

    filter_kernel: str = "Ram-Lak"
    scan_mode: str = FDK_SCAN_MODES[1]
    short_scan: bool = False
    mar_enabled: bool = False
    mar_method: str = "关闭"
    postprocess: str = "关闭"
    postprocess_strength: float = 0.0
    window_center: Optional[float] = None
    window_width: Optional[float] = None
    output_shape: Optional[tuple] = None      # 内部 (z, y, x)
    output_spacing: Optional[tuple] = None    # 内部 (dz, dy, dx)
    extra: dict = field(default_factory=dict)

    def as_dict(self):
        return {
            "filter_kernel": self.filter_kernel,
            "scan_mode": self.scan_mode,
            "short_scan": self.short_scan,
            "mar_enabled": self.mar_enabled,
            "mar_method": self.mar_method,
            "postprocess": self.postprocess,
            "postprocess_strength": self.postprocess_strength,
            "window_center": self.window_center,
            "window_width": self.window_width,
            "output_shape": self.output_shape,
            "output_spacing": self.output_spacing,
            "extra": dict(self.extra),
        }


def fdk_reconstruct(projections=None, geometry=None, config=None,
                    use_native=True):
    """FDK 重建统一入口。

    projections:
        投影数据；具体形状由后续 FDK 实现约定（可为 numpy 数组）。
    geometry:
        源/探测器几何；具体结构由后续实现约定（可为 dict 或对象）。
    config:
        FDKConfig。
    use_native:
        是否优先尝试 accelerator 中注册的 ``fdk_reconstruct``。

    当前没有注册实现时抛出 NotImplementedError，界面会提示暂未接入。
    后续注册方式：
        accelerator.register("fdk_reconstruct", wrapper)
    """
    if config is None:
        config = FDKConfig()
    if use_native:
        native = accelerator.get("fdk_reconstruct")
        if native is not None:
            return native(projections, geometry, config)
    raise NotImplementedError(
        "FDK 锥形束重建暂未接入实现；"
        "可通过 xlab.accel.accelerator 注册 fdk_reconstruct"
    )


__all__ = [
    "FDK_FILTER_KERNELS",
    "FDK_SCAN_MODES",
    "FDK_POSTPROCESS_METHODS",
    "FDK_MAR_METHODS",
    "FDKConfig",
    "fdk_reconstruct",
]
