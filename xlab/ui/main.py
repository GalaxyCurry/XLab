# -*- coding: utf-8 -*-
"""XLab 图形界面入口。"""
import sys

from PySide6.QtWidgets import QApplication

from .main_window import MedSimMainWindow


def main(argv=None):
    """创建 QApplication 和主窗口，返回 Qt 事件循环退出码。"""
    app = QApplication.instance()
    if app is None:
        app = QApplication(argv if argv is not None else sys.argv)
    window = MedSimMainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
