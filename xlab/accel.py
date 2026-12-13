# -*- coding: utf-8 -*-
"""可选的 C/C++ 动态库加速后端。

默认使用纯 Python 实现；后续可以将 C++ 编译出的 .dll/.so 通过 ctypes 包一层，
再注册到同一个函数名上。算法模块会优先调用已注册的原生函数，没有注册时自动
回退到 Python。

示例：
    from xlab.accel import accelerator
    lib = accelerator.load_library("xlab_native.dll")
    accelerator.register("drr_project", my_ctypes_wrapper)
    accelerator.register("marching_cubes_mesh", my_mc_wrapper)
"""
import ctypes
import os


class NativeAccelerator:
    """原生函数注册表；不改变任何算法的默认行为。"""

    _MISSING = object()

    def __init__(self):
        self.library = None
        self.library_path = None
        self._functions = {}

    @property
    def available(self):
        return bool(self._functions)

    def load_library(self, path=None):
        """加载动态库；默认读取 XLAB_NATIVE_LIB 环境变量。"""
        path = path or os.environ.get("XLAB_NATIVE_LIB")
        if not path:
            return None
        self.library = ctypes.CDLL(path)
        self.library_path = path
        return self.library

    def register(self, name, function):
        """注册与 Python 函数同签名的 C++ 包装函数。"""
        if not callable(function):
            raise TypeError("原生加速函数必须可调用")
        self._functions[str(name)] = function
        return function

    def unregister(self, name):
        self._functions.pop(str(name), None)

    def clear(self):
        self._functions.clear()

    def get(self, name):
        return self._functions.get(str(name))

    def has(self, name):
        return str(name) in self._functions

    def call(self, name, *args, **kwargs):
        function = self.get(name)
        if function is None:
            return self._MISSING
        return function(*args, **kwargs)

    def use(self, name, fallback, *args, **kwargs):
        function = self.get(name)
        if function is None:
            return fallback(*args, **kwargs)
        return function(*args, **kwargs)


accelerator = NativeAccelerator()
