# -*- coding: utf-8 -*-
"""三维体数据降噪参数注册表和动态库调用入口。

界面只依赖这里的三部分内容：

    DENOISE_METHODS       下拉框可选的算法名（按需求固定顺序）
    DENOISE_ALGORITHMS    每个算法的参数表（required / optional / extra_data）
    denoise_volume()      统一调用入口，返回降噪后的体数据

界面根据 ``parameters`` 动态生成参数控件；所有降噪算法均由
``src/denoise`` 下编译出的动态库执行。
"""
import numpy as np

from src.denoise import Denoise
from src.generateDictionary import (
    generateDCTDictionary, generateLegendreDictionary,
)


_DICTIONARY_GENERATORS = {
    "generateLegendreDictionary": generateLegendreDictionary,
    "generateDCTDictionary": generateDCTDictionary,
}
DICTIONARY_GENERATORS = tuple(_DICTIONARY_GENERATORS)


# ============================ 参数表 ============================
def _param(name, label, default, minimum, maximum, step=1.0, decimals=2,
           kind="float", suffix="", tooltip=""):
    """描述一个界面参数（数值 / 整数 / 布尔）。"""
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


DICTIONARY_PARAMETERS = (
    _param("N_max", "N_max", 8, 2, 16, 1, 0, kind="int"),
    _param("do3D", "do3D", False, 0, 0, 0, 0, kind="bool"),
)


DENOISE_ALGORITHMS = {
    "BlurFilter": {
        "required": ["f"],
        "optional": {"FWHM": 2.0},
        "extra_data": [],
        "inplace": True,
        "returns": "bool",
        "label": "高斯模糊",
        "description": "按半高全宽（FWHM）做三维高斯平滑。",
        "parameters": [
            _param("FWHM", "FWHM", 2.0, 0.1, 64.0, 0.1, 2,
                   tooltip="高斯核半高全宽，单位：体素"),
        ],
    },
    "MeanFilter": {
        "required": ["x"],
        "optional": {"windowRadius": 1},
        "extra_data": [],
        "inplace": True,
        "returns": "bool",
        "label": "均值滤波",
        "description": "以体素为单位的立方窗口均值滤波。",
        "parameters": [
            _param("windowRadius", "窗口半径", 1, 1, 10, 1, 0, kind="int",
                   suffix=" 体素", tooltip="窗口大小 = 2 × 半径 + 1"),
        ],
    },
    "BilateralFilter": {
        "required": ["f", "spatialFWHM", "intensityFWHM"],
        "optional": {"scale": 1.0},
        "extra_data": [],
        "inplace": True,
        "returns": "bool",
        "label": "双边滤波",
        "description": "空间域 + 灰度域联合加权，保边降噪。",
        "parameters": [
            _param("spatialFWHM", "空间 FWHM", 2.0, 0.1, 16.0, 0.1, 2,
                   suffix=" 体素"),
            _param("intensityFWHM", "灰度 FWHM", 100.0, 1.0, 4000.0, 5.0, 1,
                   suffix=" HU"),
            _param("scale", "灰度尺度", 1.0, 0.05, 10.0, 0.05, 2,
                   tooltip="灰度域 FWHM 的缩放系数"),
        ],
    },
    "PriorBilateralFilter": {
        "required": ["f", "spatialFWHM", "intensityFWHM"],
        "optional": {"prior": None},
        "extra_data": ["prior"],
        "inplace": True,
        "returns": "bool",
        "label": "先验双边滤波",
        "description": "用先验体数据作为灰度域引导的双边滤波；"
                       "未加载先验时退化为普通双边滤波。",
        "parameters": [
            _param("spatialFWHM", "空间 FWHM", 2.0, 0.1, 16.0, 0.1, 2,
                   suffix=" 体素"),
            _param("intensityFWHM", "灰度 FWHM", 100.0, 1.0, 4000.0, 5.0, 1,
                   suffix=" HU"),
        ],
    },
    "GuidedFilter": {
        "required": ["f", "r", "epsilon"],
        "optional": {"numIter": 1},
        "constraints": {"r": "min(r,10)"},
        "extra_data": [],
        "inplace": True,
        "returns": "bool",
        "label": "引导滤波",
        "description": "自引导滤波，半径上限 10 体素。",
        "parameters": [
            _param("r", "半径 r", 4, 1, 10, 1, 0, kind="int", suffix=" 体素"),
            _param("epsilon", "正则 epsilon", 400.0, 0.01, 100000.0, 10.0, 2,
                   tooltip="以 HU² 为单位；越大越平滑"),
            _param("numIter", "迭代次数", 1, 1, 10, 1, 0, kind="int"),
        ],
    },
    "DictionaryDenoising": {
        "required": ["f", "dictionary"],
        "optional": {"sparsityThreshold": 8, "epsilon": 0.0},
        "extra_data": ["dictionary"],
        "dictionary_generators": list(DICTIONARY_GENERATORS),
        "dictionary_parameters": list(DICTIONARY_PARAMETERS),
        "dictionary_format": "4D NumPy C-contiguous float32 "
                             "(numElements,N_d1,N_d2,N_d3)",
        "inplace": True,
        "returns": "bool",
        "label": "字典去噪",
        "description": "三维分块稀疏编码去噪；字典由 generateLegendreDictionary "
                       "或 generateDCTDictionary 生成。",
        "parameters": [
            _param("sparsityThreshold", "稀疏度（保留系数）", 8, 1, 64, 1, 0,
                   kind="int"),
            _param("epsilon", "系数阈值", 0.0, 0.0, 1000.0, 0.1, 2,
                   tooltip="小于该绝对值的稀疏系数置零"),
        ],
    },
    "TV_denoise": {
        "required": ["f", "delta", "beta", "numIter"],
        "optional": {"p": 1.2, "meanOverFirstDim": False},
        "extra_data": [],
        "inplace": True,
        "returns": "bool",
        "label": "全变分去噪",
        "description": "ROF 全变分去噪，p 为梯度范数指数。",
        "parameters": [
            _param("delta", "步长 delta", 0.2, 0.001, 0.5, 0.01, 3),
            _param("beta", "正则 beta", 20.0, 0.01, 500.0, 1.0, 2),
            _param("numIter", "迭代次数", 30, 1, 500, 1, 0, kind="int"),
            _param("p", "梯度指数 p", 1.2, 1.0, 2.0, 0.05, 2),
            _param("meanOverFirstDim", "逐层保持均值", False, 0, 0, 0, 0,
                   kind="bool",
                   tooltip="勾选后先减去每层均值再降噪，最后加回"),
        ],
    },
}

DENOISE_METHODS = tuple(DENOISE_ALGORITHMS)
_NATIVE_DENOISE = Denoise(backend="gpu")


def denoise_parameter_defaults(method):
    """返回某个算法的默认参数字典（不含 f / extra_data）。"""
    name = str(method or "").strip()
    spec = DENOISE_ALGORITHMS.get(name)
    if spec is None:
        raise ValueError("未知降噪算法：%s" % method)
    return {param["name"]: param["default"] for param in spec["parameters"]}


def dictionary_parameter_defaults():
    """返回字典生成参数的默认值（N_max / do3D）。"""
    return {param["name"]: param["default"]
            for param in DICTIONARY_PARAMETERS}


def _coerce_dictionary_params(params):
    params = params or {}
    defaults = dictionary_parameter_defaults()
    nmax_spec = next(param for param in DICTIONARY_PARAMETERS
                     if param["name"] == "N_max")
    nmax_value = params.get("N_max")
    if nmax_value is None:
        nmax_value = defaults["N_max"]
    nmax = int(round(float(nmax_value)))
    nmax = max(nmax_spec["min"], min(nmax_spec["max"], nmax))
    do3d_value = params.get("do3D")
    if do3d_value is None:
        do3d_value = defaults["do3D"]
    return {"N_max": nmax, "do3D": bool(do3d_value)}


def generate_dictionary(method, N_max=None, do3D=None):
    """按选择的生成方式生成字典：generateLegendreDictionary / generateDCTDictionary。"""
    name = str(method or "").strip()
    if not name:
        raise ValueError(
            "必须选择一种字典生成方式："
            "generateLegendreDictionary 或 generateDCTDictionary")
    generator = _DICTIONARY_GENERATORS.get(name)
    if generator is None:
        raise ValueError("未知字典生成方式：%s" % method)
    params = _coerce_dictionary_params({"N_max": N_max, "do3D": do3D})
    dictionary = generator(params["N_max"], do3D=params["do3D"])
    dictionary = np.asarray(dictionary, dtype=np.float32)
    if dictionary.ndim != 4:
        raise ValueError("字典需为 4D 数组 "
                         "(numElements, N_d1, N_d2, N_d3)")
    if dictionary.shape[0] == 0:
        raise ValueError("字典至少需要包含一个基向量")
    return np.ascontiguousarray(dictionary)


def _coerce_params(spec, params):
    """按参数表补齐缺省值，并做类型/范围约束。"""
    resolved = {}
    for param in spec["parameters"]:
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
    if "r" in resolved:
        # 参数表约束：r = min(r, 10)
        resolved["r"] = int(max(1, min(resolved["r"], 10)))
    if "numIter" in resolved:
        resolved["numIter"] = int(max(1, resolved["numIter"]))
    if "windowRadius" in resolved:
        resolved["windowRadius"] = int(max(1, resolved["windowRadius"]))
    return resolved


# ============================ 统一入口 ============================
def denoise_volume(volume, method, params=None, extra_data=None):
    """三维降噪统一入口。

    volume      待处理体数据 (z, y, x)，不会被修改
    method      算法名（见 DENOISE_METHODS）
    params      算法参数；缺省值按参数表自动补齐
    extra_data  额外数据（如 prior 先验体数据、dictionary 字典）
    """
    method = str(method or "").strip()
    if method not in DENOISE_ALGORITHMS:
        raise ValueError("未知降噪算法：%s" % method)
    spec = DENOISE_ALGORITHMS[method]
    resolved = _coerce_params(spec, params)
    extra = dict(extra_data or {})

    data = np.asarray(volume, dtype=np.float32)
    if data.ndim not in (2, 3):
        raise ValueError("降噪需要二维或三维体数据")
    if method in ("DictionaryDenoising", "TV_denoise") and data.ndim != 3:
        raise ValueError("%s 需要三维体数据" % method)

    work = np.array(data, dtype=np.float32, order="C", copy=True)
    if method == "BlurFilter":
        succeeded = _NATIVE_DENOISE.BlurFilter(work, resolved["FWHM"])
    elif method == "MeanFilter":
        succeeded = _NATIVE_DENOISE.MeanFilter(work, resolved["windowRadius"])
    elif method == "BilateralFilter":
        succeeded = _NATIVE_DENOISE.BilateralFilter(
            work, resolved["spatialFWHM"], resolved["intensityFWHM"],
            resolved["scale"])
    elif method == "PriorBilateralFilter":
        prior = extra.get("prior")
        if prior is not None:
            prior = np.asarray(prior, dtype=np.float32)
            if prior.shape != work.shape:
                raise ValueError("先验体数据尺寸与待处理体数据不一致")
            prior = np.ascontiguousarray(prior)
        succeeded = _NATIVE_DENOISE.PriorBilateralFilter(
            work, resolved["spatialFWHM"], resolved["intensityFWHM"], prior)
    elif method == "GuidedFilter":
        succeeded = _NATIVE_DENOISE.GuidedFilter(
            work, resolved["r"], resolved["epsilon"], resolved["numIter"])
    elif method == "DictionaryDenoising":
        dictionary = extra.get("dictionary")
        if dictionary is None:
            raise ValueError(
                "DictionaryDenoising 必须指定字典：请选择 "
                "generateLegendreDictionary 或 generateDCTDictionary 生成")
        dictionary = np.asarray(dictionary, dtype=np.float32)
        if dictionary.ndim != 4:
            raise ValueError("字典需为 4D 数组 "
                             "(numElements, N_d1, N_d2, N_d3)")
        dictionary = np.ascontiguousarray(dictionary)
        if dictionary.shape[0] == 0:
            raise ValueError("字典至少需要包含一个基向量")
        flattened = dictionary.reshape(dictionary.shape[0], -1)
        norms = np.linalg.norm(flattened, axis=1, keepdims=True)
        dictionary = np.ascontiguousarray(
            (flattened / np.maximum(norms, 1e-6)).reshape(dictionary.shape))
        succeeded = _NATIVE_DENOISE.dictionaryDenoising(
            work, dictionary, resolved["epsilon"],
            min(resolved["sparsityThreshold"], dictionary.shape[0]))
    else:
        succeeded = _NATIVE_DENOISE.TV_denoise(
            work, resolved["delta"], resolved["beta"], resolved["numIter"],
            resolved["p"], resolved["meanOverFirstDim"])
        return np.ascontiguousarray(succeeded, dtype=np.float32)

    if not succeeded:
        raise RuntimeError("降噪动态库执行失败：%s" % method)
    return work


__all__ = [
    "DENOISE_ALGORITHMS",
    "DENOISE_METHODS",
    "DICTIONARY_GENERATORS",
    "DICTIONARY_PARAMETERS",
    "dictionary_parameter_defaults",
    "generate_dictionary",
    "generateLegendreDictionary",
    "generateDCTDictionary",
    "denoise_parameter_defaults",
    "denoise_volume",
]
