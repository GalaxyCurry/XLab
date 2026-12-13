# -*- coding: utf-8 -*-
"""XLab 医学影像仿真包。

核心算法模块可以独立导入（例如 ``from xlab.drr import drr_project``），
主窗口位于 ``xlab.ui.main_window``。
"""
__version__ = "0.2.0"

from .accel import accelerator

__all__ = ["accelerator", "__version__"]

