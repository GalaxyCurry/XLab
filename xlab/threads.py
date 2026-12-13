# -*- coding: utf-8 -*-
"""后台算法线程。"""
from PySide6.QtCore import QThread, Signal


class AlgorithmThread(QThread):
    """后台算法线程，避免批量 DRR 时界面卡死。"""

    progress = Signal(int)
    done = Signal(bool, str, object)

    def __init__(self, func, *args, **kwargs):
        super().__init__()
        self.func = func
        self.args = args
        self.kwargs = kwargs

    def run(self):
        try:
            result = self.func(*self.args, progress_cb=self.progress.emit,
                               **self.kwargs)
            self.done.emit(True, "完成", result)
        except Exception as exc:  # pragma: no cover - 运行时兜底
            self.done.emit(False, "%s: %s" % (type(exc).__name__, exc), None)




