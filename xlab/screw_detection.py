# -*- coding: utf-8 -*-
"""螺钉识别算法接口（预留动态库接入）。

界面只使用这里的：

    SCREW_METHODS           下拉框选项（传统方法 / 深度学习）
    SCREW_METHOD_KEYS       界面显示名 → 算法库方法键
    ScrewDetectionConfig    传给算法库的参数对象
    ScrewDetectionResult    算法库返回结果的约定结构
    detect_screws()         统一调用入口

后续接入 C/C++ 动态库时，把包装函数注册到
``xlab.accel.accelerator`` 即可：

    accelerator.register("detect_screws", wrapper)
    # wrapper(volume, spacing, config) -> ScrewDetectionResult

未注册实现时 ``detect_screws`` 抛出 NotImplementedError，界面只提示
“算法接口未接入”，不影响其它功能。
"""
from dataclasses import dataclass, field

import numpy as np

from .accel import accelerator


SCREW_METHODS = ("传统方法", "深度学习")
SCREW_METHOD_KEYS = {
    "传统方法": "traditional",
    "深度学习": "deep_learning",
}


@dataclass
class ScrewDetectionConfig:
    """螺钉识别参数（与动态库约定一致）。"""

    method: str = "traditional"       # traditional / deep_learning
    threshold_hu: float = 800.0       # 螺钉金属阈值
    min_length_mm: float = 10.0       # 螺钉最小长度
    extra: dict = field(default_factory=dict)

    def as_dict(self):
        return {
            "method": self.method,
            "threshold_hu": float(self.threshold_hu),
            "min_length_mm": float(self.min_length_mm),
            "extra": dict(self.extra),
        }


@dataclass
class ScrewDetectionResult:
    """螺钉识别结果约定。

    mask     与体数据同形状的二值数组（可选）
    screws   每颗螺钉的字典列表，建议字段：
             position_mm / axis / length_mm / diameter_mm / score
    method   实际使用的算法键
    message  附加说明，界面会显示在状态栏
    """

    mask: object = None
    screws: tuple = ()
    method: str = "traditional"
    message: str = ""

    def count(self):
        return len(self.screws)


def detect_screws(volume, spacing, config=None, use_native=True):
    """螺钉识别统一入口。

    volume   体数据 (z, y, x)
    spacing  体素间距 (dz, dy, dx)，单位 mm
    config   ScrewDetectionConfig；None 时使用默认值
    use_native  是否尝试 accelerator 中注册的 ``detect_screws``

    当前只定义接口：``traditional`` 与 ``deep_learning`` 两种方法都由
    后续算法动态库提供实现。
    """
    if config is None:
        config = ScrewDetectionConfig()
    if not isinstance(config, ScrewDetectionConfig):
        raise TypeError("config 必须是 ScrewDetectionConfig")

    native = accelerator.get("detect_screws") if use_native else None
    if native is None:
        raise NotImplementedError(
            "螺钉识别算法接口已预留（%s），尚未接入算法动态库；"
            "可通过 xlab.accel.accelerator.register('detect_screws', wrapper) 注册"
            % SCREW_METHODS
        )

    data = np.ascontiguousarray(volume, dtype=np.float32)
    return native(data, tuple(float(v) for v in spacing), config)


__all__ = [
    "SCREW_METHODS",
    "SCREW_METHOD_KEYS",
    "ScrewDetectionConfig",
    "ScrewDetectionResult",
    "detect_screws",
]
