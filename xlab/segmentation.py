# -*- coding: utf-8 -*-
"""二维/三维分割与形态学后处理。"""
import numpy as np

from .deps import SCIPY_AVAILABLE, ndi, SKIMAGE_AVAILABLE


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




