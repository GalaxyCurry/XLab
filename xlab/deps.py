# -*- coding: utf-8 -*-
"""可选第三方依赖检测。

所有算法模块只通过这里获取可选库，缺失时能给出明确回退路径。
"""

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


