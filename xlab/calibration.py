# -*- coding: utf-8 -*-
"""CT 校准项注册表与算法调用接口。

“三维重建 → 校准参数”面板根据 ``CALIBRATION_ITEMS`` 动态生成：新增校准项只需
在 ``CALIBRATION_ITEMS`` 中追加一项（``key`` / ``label`` / ``parameters``），
界面会自动增加下拉选项和对应参数控件，无需修改界面代码。

当前只提供空气校准、几何校准的界面与接口占位，不包含具体校准算法。后续接入
算法时，把实现注册到 ``xlab.accel.accelerator`` 即可：

    accelerator.register("calibration:air", wrapper)       # 按校准项注册
    # 或注册统一分发器
    accelerator.register("run_calibration", dispatcher)

    # wrapper(volume, spacing, params) -> 可选结果（dict / None）
    # dispatcher(item_key, volume, spacing, params) -> 可选结果
    # 若返回 dict 且包含 "message"，界面会在状态栏显示该说明。

未注册任何实现时 ``run_calibration`` 抛出 NotImplementedError，界面只提示
“校准算法接口已预留”，不影响其它功能。
"""
import numpy as np

from .accel import accelerator


def _param(name, label, default, minimum, maximum, step=1.0, decimals=2,
           kind="float", suffix="", tooltip=""):
    """描述一个校准参数（数值 / 整数 / 布尔）。"""
    return {
        "name": name,
        "label": label,
        "default": default,
        "min": minimum,
        "max": maximum,
        "step": step,
        "decimals": decimals,
        "kind": kind,
        "suffix": suffix,
        "tooltip": tooltip,
    }


CALIBRATION_ITEMS = (
    {
        "key": "air",
        "label": "空气校准",
        "description": "空气扫描校准（接口占位，算法待接入）",
        "parameters": (
            _param("reference_hu", "参考空气 HU", -1000.0, -2000.0, 2000.0,
                   10.0, 1, suffix=" HU"),
            _param("tolerance_hu", "容差", 50.0, 0.0, 1000.0, 1.0, 1,
                   suffix=" HU"),
        ),
    },
    {
        "key": "geometry",
        "label": "几何校准",
        "description": "几何参数校准（接口占位，算法待接入）",
        "parameters": (
            _param("center_x_mm", "旋转中心偏移 X", 0.0, -500.0, 500.0,
                   0.1, 2, suffix=" mm"),
            _param("center_y_mm", "旋转中心偏移 Y", 0.0, -500.0, 500.0,
                   0.1, 2, suffix=" mm"),
            _param("detector_tilt_deg", "探测器倾角", 0.0, -90.0, 90.0,
                   0.1, 2, suffix=" °"),
        ),
    },
)

_CALIBRATION_BY_KEY = {item["key"]: item for item in CALIBRATION_ITEMS}


def get_calibration_item(key):
    """按 key 获取校准项定义；不存在时返回 None。"""
    return _CALIBRATION_BY_KEY.get(str(key or "").strip())


def calibration_parameter_defaults(key):
    """返回某个校准项的默认参数字典。"""
    item = get_calibration_item(key)
    if item is None:
        raise ValueError("未知校准项：%s" % key)
    return {param["name"]: param["default"] for param in item["parameters"]}


def _coerce_params(item, params):
    """按参数表补齐缺省值，并做类型 / 范围约束。"""
    resolved = {}
    for param in item["parameters"]:
        name = param["name"]
        value = (params or {}).get(name, param["default"])
        kind = param.get("kind", "float")
        if kind == "bool":
            resolved[name] = bool(value)
        elif kind == "int":
            resolved[name] = int(round(float(value)))
        else:
            resolved[name] = float(value)
        if kind != "bool":
            resolved[name] = max(param["min"], min(param["max"], resolved[name]))
    return resolved


def run_calibration(key, volume, spacing, params=None, use_native=True):
    """校准算法统一入口。

    key      校准项 key（见 CALIBRATION_ITEMS，例如 air / geometry）
    volume   体数据 (z, y, x)
    spacing  体素间距 (dz, dy, dx)，单位 mm
    params   校准参数；缺省值按参数表自动补齐
    use_native  是否优先调用 accelerator 中注册的实现
    """
    item = get_calibration_item(key)
    if item is None:
        raise ValueError("未知校准项：%s" % key)
    resolved = _coerce_params(item, params)
    data = np.asarray(volume, dtype=np.float32)
    spacing_tuple = tuple(float(value) for value in spacing)

    if use_native:
        algorithm = accelerator.get("calibration:" + item["key"])
        if algorithm is not None:
            return algorithm(data, spacing_tuple, resolved)
        dispatcher = accelerator.get("run_calibration")
        if dispatcher is not None:
            return dispatcher(item["key"], data, spacing_tuple, resolved)

    raise NotImplementedError(
        "校准算法接口已预留（%s），尚未接入算法实现；可通过 "
        "xlab.accel.accelerator.register('calibration:%s', wrapper) 注册"
        % (item["label"], item["key"])
    )


__all__ = [
    "CALIBRATION_ITEMS",
    "get_calibration_item",
    "calibration_parameter_defaults",
    "run_calibration",
]
