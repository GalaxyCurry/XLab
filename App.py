# -*- coding: utf-8 -*-
"""XLab 入口与向后兼容门面。

实际代码已按模块拆分：

    xlab.deps           可选依赖检测
    xlab.constants      公共常量
    xlab.utils          数值/旋转/斜切/图像工具
    xlab.phantom        数字体模
    xlab.fileio         DICOM/NIfTI/PNG/STL 读写
    xlab.drr            DRR 投影
    xlab.spectrum       能谱与滤过
    xlab.segmentation   分割
    xlab.denoising      三维降噪（Blur/Mean/Bilateral/PriorBilateral/Guided/Dictionary/TV）
    xlab.screw_detection 螺钉识别算法接口
    xlab.reconstruction Marching Cubes
    xlab.rendering      切片/网格/C 臂渲染
    xlab.widgets        视图控件
    xlab.ui             主窗口与界面入口

保留本文件是为了兼容原来的 ``import App`` / ``python App.py`` 用法。
"""

from xlab.accel import accelerator
from xlab.calibration import *
from xlab.cbct import *
from xlab.constants import *
from xlab.constants import _SHEPP_LOGAN_3D
from xlab.denoising import *
from xlab.drr import *
from xlab.deps import *
from xlab.fileio import *
from xlab.knowledge import *
from xlab.phantom import *
from xlab.phantom import _PHANTOM_DEFAULTS
from xlab.plotting import *
from xlab.reconstruction import *
from xlab.rendering.carm import *
from xlab.rendering.mesh import *
from xlab.rendering.slice_image import *
from xlab.screw_detection import *
from xlab.segmentation import *
from xlab.spectrum import *
from xlab.spectrum import _FILTERS, _FILTER_MATERIALS, _FILTER_SPECS
from xlab.threads import *
from xlab.ui.knowledge_dialog import KnowledgeDialog
from xlab.ui.main import main
from xlab.ui.main_window import MedSimMainWindow
from xlab.utils import *
from xlab.widgets.carm_view import CArmView
from xlab.widgets.measure_view import MeasureGraphicsView
from xlab.widgets.mesh_view import MeshGraphicsView
from xlab.widgets.oblique_view import ObliqueView
from xlab.widgets.slice_view import SliceView


if __name__ == "__main__":
    raise SystemExit(main())




