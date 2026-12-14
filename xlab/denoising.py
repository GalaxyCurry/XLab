# -*- coding: utf-8 -*-
"""三维体数据降噪算法与参数注册表。

界面只依赖这里的三部分内容：

    DENOISE_METHODS       下拉框可选的算法名（按需求固定顺序）
    DENOISE_ALGORITHMS    每个算法的参数表（required / optional / extra_data）
    denoise_volume()      统一调用入口，返回降噪后的体数据

参数表与原生算法库保持一致（``f`` 为待处理体数据，``inplace=True``、
``returns="bool"``）：界面根据 ``parameters`` 动态生成参数控件。后续接入
C/C++ 动态库时，只需把包装函数注册到 ``xlab.accel.accelerator``：

    accelerator.register("denoise_volume", wrapper)
    # wrapper(volume, method, params, extra_data) -> numpy 数组
"""
import numpy as np

from .accel import accelerator
from .deps import SCIPY_AVAILABLE, ndi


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
        "dictionary_format": "4D NumPy C-contiguous float32 "
                             "(numElements,N_d1,N_d2,N_d3)",
        "inplace": True,
        "returns": "bool",
        "label": "字典去噪",
        "description": "三维分块稀疏编码去噪；"
                       "未加载字典时按体数据自动构建完备字典。",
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


def denoise_parameter_defaults(method):
    """返回某个算法的默认参数字典（不含 f / extra_data）。"""
    name = str(method or "").strip()
    spec = DENOISE_ALGORITHMS.get(name)
    if spec is None:
        raise ValueError("未知降噪算法：%s" % method)
    return {param["name"]: param["default"] for param in spec["parameters"]}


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


# ============================ 通用小工具 ============================
def _require_scipy():
    if not SCIPY_AVAILABLE:
        raise RuntimeError("三维降噪需要 scipy（pip install scipy）")


def _axis_shift(array, axis, shift):
    """沿指定轴平移数组（边界复制），shift > 0 表示向后取邻居。"""
    shift = int(shift)
    if shift == 0:
        return array
    pad = [(0, 0)] * array.ndim
    pad[axis] = (max(shift, 0), max(-shift, 0))
    padded = np.pad(array, pad, mode="edge")
    index = [slice(None)] * array.ndim
    offset = abs(shift)
    if shift > 0:
        index[axis] = slice(0, array.shape[axis])
    else:
        index[axis] = slice(offset, offset + array.shape[axis])
    return padded[tuple(index)]


def _patch_window(shape):
    """三维 Hann 窗，避免分块重建出现拼接缝。"""
    axes = []
    for size in shape:
        size = int(size)
        if size <= 1:
            axes.append(np.ones(1, dtype=np.float32))
        else:
            axes.append(np.maximum(np.hanning(size).astype(np.float32), 0.05))
    window = (axes[0][:, None, None]
              * axes[1][None, :, None]
              * axes[2][None, None, :])
    return window


def _sliding_windows(array, patch_shape):
    """返回滑动窗口视图（兼容没有 sliding_window_view 的旧版 numpy）。"""
    try:
        from numpy.lib.stride_tricks import sliding_window_view
    except ImportError:  # pragma: no cover - numpy < 1.20
        sliding_window_view = None
    if sliding_window_view is not None:
        return sliding_window_view(array, patch_shape)
    shape = tuple(int(array.shape[i]) - int(patch_shape[i]) + 1
                  for i in range(array.ndim))
    if any(size <= 0 for size in shape):
        raise ValueError("分块尺寸 %s 超出体数据 %s"
                         % (tuple(patch_shape), array.shape))
    strides = tuple(array.strides[i] for i in range(array.ndim))
    return np.lib.stride_tricks.as_strided(
        array, shape=shape + tuple(int(v) for v in patch_shape),
        strides=strides + strides, writeable=False)


# ============================ 各算法实现 ============================
def _denoise_blur(f, extra, FWHM=2.0):
    """BlurFilter：按 FWHM 做三维高斯模糊。"""
    _require_scipy()
    sigma = max(float(FWHM), 1e-3) / 2.3548200450309493
    result = ndi.gaussian_filter(f, sigma=sigma, mode="nearest")
    f[...] = np.asarray(result, dtype=np.float32)


def _denoise_mean(f, extra, windowRadius=1):
    """MeanFilter：立方窗口均值滤波。"""
    _require_scipy()
    size = 2 * int(windowRadius) + 1
    result = ndi.uniform_filter(f, size=size, mode="nearest")
    f[...] = np.asarray(result, dtype=np.float32)


def _bilateral_pass(f, spatial_sigma, range_sigma, guide):
    """可分离三维双边滤波：依次沿 z / y / x 做一维双边加权。"""
    radius = max(1, int(np.ceil(2.0 * spatial_sigma)))
    result = np.asarray(f, dtype=np.float32)
    for axis in range(result.ndim):
        current = result
        axis_guide = current if guide is None else guide
        acc = np.zeros_like(current)
        weight_sum = np.zeros_like(current)
        for shift in range(-radius, radius + 1):
            spatial = float(np.exp(-0.5 * (shift / spatial_sigma) ** 2))
            if spatial < 1e-6:
                continue
            shifted = _axis_shift(current, axis, shift)
            guide_shifted = _axis_shift(axis_guide, axis, shift)
            diff = guide_shifted - axis_guide
            weight = spatial * np.exp(-0.5 * (diff / range_sigma) ** 2)
            acc += weight * shifted
            weight_sum += weight
        result = acc / np.maximum(weight_sum, 1e-6)
    return result.astype(np.float32, copy=False)


def _denoise_bilateral(f, extra, spatialFWHM=2.0, intensityFWHM=100.0,
                       scale=1.0):
    """BilateralFilter：空间/灰度双域加权。"""
    spatial_sigma = max(float(spatialFWHM), 1e-3) / 2.3548200450309493
    range_sigma = (max(float(intensityFWHM) * max(float(scale), 1e-6), 1e-3)
                   / 2.3548200450309493)
    f[...] = _bilateral_pass(f, spatial_sigma, range_sigma, None)


def _denoise_prior_bilateral(f, extra, spatialFWHM=2.0, intensityFWHM=100.0):
    """PriorBilateralFilter：用 prior 作为灰度域引导。"""
    prior = extra.get("prior")
    if prior is not None:
        prior = np.asarray(prior, dtype=np.float32)
        if prior.shape != f.shape:
            raise ValueError("先验体数据尺寸与待处理体数据不一致")
    spatial_sigma = max(float(spatialFWHM), 1e-3) / 2.3548200450309493
    range_sigma = max(float(intensityFWHM), 1e-3) / 2.3548200450309493
    f[...] = _bilateral_pass(f, spatial_sigma, range_sigma, prior)


def _denoise_guided(f, extra, r=4, epsilon=400.0, numIter=1):
    """GuidedFilter：三维自引导滤波。"""
    _require_scipy()
    radius = int(max(1, min(int(r), 10)))
    size = 2 * radius + 1
    eps = max(float(epsilon), 1e-6)
    current = np.asarray(f, dtype=np.float32)
    for _ in range(max(1, int(numIter))):
        mean_i = ndi.uniform_filter(current, size=size, mode="nearest")
        mean_ii = ndi.uniform_filter(current * current, size=size,
                                     mode="nearest")
        variance = np.maximum(mean_ii - mean_i * mean_i, 0.0)
        a = variance / (variance + eps)
        b = mean_i - a * mean_i
        mean_a = ndi.uniform_filter(a, size=size, mode="nearest")
        mean_b = ndi.uniform_filter(b, size=size, mode="nearest")
        current = (mean_a * current + mean_b).astype(np.float32, copy=False)
    f[...] = current


def _gradient_forward(u):
    """前向差分梯度（与后向差分散度配套，TV 梯度下降更稳定）。"""
    gz = np.zeros_like(u)
    gy = np.zeros_like(u)
    gx = np.zeros_like(u)
    gz[:-1] = u[1:] - u[:-1]
    gy[:, :-1] = u[:, 1:] - u[:, :-1]
    gx[:, :, :-1] = u[:, :, 1:] - u[:, :, :-1]
    return gz, gy, gx


def _divergence_backward(qz, qy, qx):
    """后向差分散度：div(q) = ∂qz/∂z + ∂qy/∂y + ∂qx/∂x。"""
    out = np.zeros_like(qz)
    out[0] += qz[0]
    out[1:-1] += qz[1:-1] - qz[:-2]
    out[-1] += -qz[-2]
    out[:, 0] += qy[:, 0]
    out[:, 1:-1] += qy[:, 1:-1] - qy[:, :-2]
    out[:, -1] += -qy[:, -2]
    out[:, :, 0] += qx[:, :, 0]
    out[:, :, 1:-1] += qx[:, :, 1:-1] - qx[:, :, :-2]
    out[:, :, -1] += -qx[:, :, -2]
    return out


def _denoise_tv(f, extra, delta=0.2, beta=20.0, numIter=30, p=1.2,
                meanOverFirstDim=False):
    """TV_denoise：ROF 全变分去噪（前向梯度 / 后向散度梯度下降）。"""
    exponent = float(np.clip(float(p), 1.0, 2.0))
    if exponent <= 1.0 + 1e-6:
        exponent = 1.001
    lam = max(float(beta), 0.0)
    step = float(np.clip(float(delta), 1e-3, 0.24))
    eps = 1e-6

    base = np.asarray(f, dtype=np.float32)
    if base.ndim != 3:
        raise ValueError("TV_denoise 需要三维体数据")
    slice_mean = None
    if bool(meanOverFirstDim):
        flat = base.reshape(base.shape[0], -1)
        slice_mean = flat.mean(axis=1).reshape(
            (base.shape[0],) + (1,) * (base.ndim - 1)).astype(np.float32)
        work = base - slice_mean
    else:
        work = base.copy()

    u = work.copy()
    for _ in range(max(1, int(numIter))):
        gz, gy, gx = _gradient_forward(u)
        magnitude = (np.abs(gz) ** exponent
                     + np.abs(gy) ** exponent
                     + np.abs(gx) ** exponent) ** (1.0 / exponent)
        magnitude = np.maximum(magnitude, eps)
        scale = magnitude ** (1.0 - exponent)
        qz = scale * np.maximum(np.abs(gz), eps) ** (exponent - 2.0) * gz
        qy = scale * np.maximum(np.abs(gy), eps) ** (exponent - 2.0) * gy
        qx = scale * np.maximum(np.abs(gx), eps) ** (exponent - 2.0) * gx
        divergence = _divergence_backward(qz, qy, qx)
        u = u - step * ((u - work) - lam * divergence)

    if slice_mean is not None:
        u = u + slice_mean
    f[...] = np.asarray(u, dtype=np.float32)


def _resolve_patch_shape(volume, requested=(4, 4, 4)):
    """把请求的分块尺寸限制在体数据范围内。"""
    return tuple(max(1, min(int(size), int(dim)))
                 for size, dim in zip(requested, volume.shape))


def _default_rng(seed=0):
    """兼容新旧 numpy 的随机数生成器。"""
    try:
        return np.random.default_rng(seed)
    except AttributeError:  # pragma: no cover - numpy < 1.17
        return np.random.RandomState(seed)


def _build_default_dictionary(volume, patch_shape, num_atoms, seed=0):
    """从体数据本身采样三维小块并正交化，得到完备字典。"""
    windows = _sliding_windows(volume, patch_shape)
    starts = windows.shape[:volume.ndim]
    total = int(np.prod(starts))
    count = int(max(1, min(int(num_atoms), total)))
    rng = _default_rng(seed)
    flat_index = rng.choice(total, size=count, replace=False)
    coords = np.unravel_index(flat_index, starts)
    patches = np.asarray(windows[coords], dtype=np.float32)
    patches = patches.reshape(count, -1)
    patches -= patches.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(patches, axis=1, keepdims=True)
    patches /= np.maximum(norms, 1e-6)
    basis, _ = np.linalg.qr(patches.T.astype(np.float64))
    return basis.T.astype(np.float32)


def _denoise_dictionary(f, extra, sparsityThreshold=8, epsilon=0.0):
    """DictionaryDenoising：三维分块稀疏编码去噪。"""
    if f.ndim != 3:
        raise ValueError("DictionaryDenoising 需要三维体数据")
    dictionary = extra.get("dictionary")
    if dictionary is None:
        patch_shape = _resolve_patch_shape(f, (4, 4, 4))
        dictionary = _build_default_dictionary(
            f, patch_shape, max(16, int(sparsityThreshold) * 8))
    else:
        dictionary = np.asarray(dictionary, dtype=np.float32)
        if dictionary.ndim != 4:
            raise ValueError("字典需为 4D 数组 "
                             "(numElements, N_d1, N_d2, N_d3)")
        patch_shape = tuple(int(size) for size in dictionary.shape[1:])
        dictionary = dictionary.reshape(dictionary.shape[0], -1)
        if any(size > dim for size, dim in zip(patch_shape, f.shape)):
            raise ValueError("字典小块尺寸 %s 超出体数据尺寸 %s"
                             % (patch_shape, f.shape))

    num_atoms, patch_length = dictionary.shape
    norms = np.linalg.norm(dictionary, axis=1, keepdims=True)
    dictionary = dictionary / np.maximum(norms, 1e-6)
    keep = int(max(1, min(int(sparsityThreshold), num_atoms)))
    threshold = max(float(epsilon), 0.0)

    window = _patch_window(patch_shape)
    output = np.zeros_like(f, dtype=np.float32)
    weight_sum = np.zeros_like(f, dtype=np.float32)
    windows = _sliding_windows(f, patch_shape)
    starts = windows.shape[:f.ndim]
    step = tuple(max(1, size // 2) for size in patch_shape)

    chunk = 48
    for z0 in range(0, starts[0], chunk):
        z1 = min(starts[0], z0 + chunk)
        block = windows[z0:z1, ::step[1], ::step[2]]
        block_shape = block.shape
        count = int(np.prod(block_shape[:3]))
        patches = np.ascontiguousarray(block).reshape(count, patch_length)
        coeffs = patches @ dictionary.T
        if threshold > 0.0:
            coeffs[np.abs(coeffs) < threshold] = 0.0
        if keep < num_atoms:
            drop = num_atoms - keep
            order = np.argpartition(np.abs(coeffs), drop - 1,
                                    axis=1)[:, :drop]
            rows = np.arange(coeffs.shape[0])[:, None]
            coeffs[rows, order] = 0.0
        rebuilt = (coeffs @ dictionary).reshape(block_shape)
        for iz in range(patch_shape[0]):
            oz = slice(z0 + iz, z1 + iz)
            for iy in range(patch_shape[1]):
                oy = slice(iy, iy + (block_shape[1] - 1) * step[1] + 1,
                           step[1])
                for ix in range(patch_shape[2]):
                    ox = slice(ix, ix + (block_shape[2] - 1) * step[2] + 1,
                               step[2])
                    weight = float(window[iz, iy, ix])
                    output[oz, oy, ox] += rebuilt[:, :, :, iz, iy, ix] * weight
                    weight_sum[oz, oy, ox] += weight

    f[...] = output / np.maximum(weight_sum, 1e-6)


_PY_IMPLEMENTATIONS = {
    "BlurFilter": _denoise_blur,
    "MeanFilter": _denoise_mean,
    "BilateralFilter": _denoise_bilateral,
    "PriorBilateralFilter": _denoise_prior_bilateral,
    "GuidedFilter": _denoise_guided,
    "DictionaryDenoising": _denoise_dictionary,
    "TV_denoise": _denoise_tv,
}


# ============================ 统一入口 ============================
def denoise_volume(volume, method, params=None, extra_data=None, use_native=True):
    """三维降噪统一入口。

    volume      待处理体数据 (z, y, x)，不会被修改
    method      算法名（见 DENOISE_METHODS）
    params      算法参数；缺省值按参数表自动补齐
    extra_data  额外数据（如 prior 先验体数据、dictionary 字典）
    use_native  是否优先调用 accelerator 中注册的 ``denoise_volume``

    原生实现约定：``wrapper(volume, method, params, extra_data)`` 返回处理后
    的 numpy 数组；若返回 None / bool，则认为它已就地处理传入的数组副本。
    """
    method = str(method or "").strip()
    if method not in DENOISE_ALGORITHMS:
        raise ValueError("未知降噪算法：%s" % method)
    spec = DENOISE_ALGORITHMS[method]
    resolved = _coerce_params(spec, params)
    extra = dict(extra_data or {})

    data = np.ascontiguousarray(volume, dtype=np.float32)
    if data.ndim not in (2, 3):
        raise ValueError("降噪需要二维或三维体数据")

    native = accelerator.get("denoise_volume") if use_native else None
    if native is not None:
        result = native(data, method, resolved, extra)
        if isinstance(result, np.ndarray):
            return np.ascontiguousarray(result, dtype=np.float32)
        return data

    work = np.array(data, dtype=np.float32, copy=True)
    _PY_IMPLEMENTATIONS[method](work, extra, **resolved)
    return work


__all__ = [
    "DENOISE_ALGORITHMS",
    "DENOISE_METHODS",
    "denoise_parameter_defaults",
    "denoise_volume",
]
