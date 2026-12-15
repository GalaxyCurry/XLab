# -*- coding: utf-8 -*-
"""XLab 主窗口。"""
import json
import os
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QAction, QBrush, QColor, QImage, QLinearGradient, QPainter, QPainterPath,
    QPen, QPixmap, QPolygonF,
)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDockWidget, QDoubleSpinBox, QFileDialog,
    QFormLayout, QFrame, QGraphicsEllipseItem, QGraphicsLineItem,
    QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView, QGridLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSlider,
    QSpinBox, QSplitter, QStatusBar, QTabWidget, QToolBar, QVBoxLayout, QWidget,
)

from ..deps import *
from ..cbct import (
    FDK_FILTER_KERNELS, FDK_SCAN_MODES, FDK_MAR_METHODS, FDKConfig,
    fdk_reconstruct,
)
from ..constants import *
from ..utils import *
from ..phantom import *
from ..fileio import *
from ..drr import *
from ..spectrum import *
from ..segmentation import *
from ..reconstruction import *
from ..plotting import *
from ..spectrum import _FILTER_MATERIALS, _FILTER_SPECS, _FILTERS
from ..threads import *
from ..denoising import (
    DENOISE_ALGORITHMS, DENOISE_METHODS, DICTIONARY_GENERATORS,
    DICTIONARY_PARAMETERS, dictionary_parameter_defaults,
    generate_dictionary, denoise_volume,
)
from ..screw_detection import (
    SCREW_METHODS, SCREW_METHOD_KEYS, ScrewDetectionConfig,
    ScrewDetectionResult, detect_screws,
)
from ..calibration import (
    CALIBRATION_ITEMS, get_calibration_item,
    run_calibration as execute_calibration,
)
from ..widgets.carm_view import CArmView
from ..widgets.slice_view import SliceView
from ..widgets.oblique_view import ObliqueView
from ..widgets.measure_view import MeasureGraphicsView
from ..widgets.mesh_view import MeshGraphicsView
from .knowledge_dialog import KnowledgeDialog


class MedSimMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("XLAB")
        self.resize(1680, 980)

        # 全局数据
        self.current_ct = None        # 三维 CT 数据 (z, y, x), 单位 HU
        self.ct_spacing = (1.0, 1.0, 1.0)
        self.current_drr = None       # DRR 二维图像
        self.drr_pixel_mm = (0.3, 0.3)
        self.current_seg2d = None     # 二维分割结果
        self.current_seg3d = None     # 三维分割结果
        self.recon_mesh = None        # (verts, faces, normals)
        self.last_spectrum = None     # (energy, counts)
        self.layer_items = {}         # 图层管理项
        self.measure_enabled = False
        self._slice_cursor = None     # 三视图联动光标 (z, y, x)
        self.mpr_recon_volume = None
        self.mpr_recon_spacing = None
        self.mpr_rotation = np.eye(3)
        self._path_pick_mode = False
        self._path_points = []
        self._batch_thread = None
        # 三维后处理状态
        self.denoised_volume = None       # 降噪结果
        self.denoised_spacing = None
        self.denoise_source_volume = None  # 降噪时使用的原始数组引用
        self.denoise_source_key = "original"
        self.denoise_method = ""
        self.denoise_enabled = False      # 三视图/三维是否显示降噪结果
        self.prior_volume = None          # 先验双边滤波的先验数据
        self.denoise_dictionary = None    # 字典去噪的字典（按选择生成并缓存）
        self._prior_name = ""
        self.dictionary_generator_name = ""
        dictionary_defaults = dictionary_parameter_defaults()
        self.dictionary_nmax_value = int(dictionary_defaults["N_max"])
        self.dictionary_do3d_value = bool(dictionary_defaults["do3D"])
        self._dictionary_cache_key = None
        self.dictionary_generator_combo = None
        self.dictionary_nmax_spin = None
        self.dictionary_do3d_check = None
        self.denoise_param_widgets = {}
        self.calibration_param_widgets = {}
        self.screw_result = None
        self._knowledge_dialog = None
        self.presets_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))), "presets.json"
        )

        self._create_menus()
        self._create_toolbar()
        self._create_central_view()
        self._create_left_dock()
        self._create_right_dock()
        self.resizeDocks([self.left_dock], [400], Qt.Orientation.Horizontal)
        self.resizeDocks([self.right_dock], [300], Qt.Orientation.Horizontal)
        self._create_status_bar()

        self.ssd_spin.valueChanged.connect(self._update_carm)
        self.sid_spin.valueChanged.connect(self._update_carm)
        self.angle_spin.valueChanged.connect(self._update_carm)
        self.detector_rx_spin.valueChanged.connect(self._update_carm)
        self.detector_ry_spin.valueChanged.connect(self._update_carm)
        self.detector_rz_spin.valueChanged.connect(self._update_carm)
        self._update_carm()

    # ---------------------------- 顶部菜单与工具栏 ----------------------------
    def _add_action(self, container, text, slot):
        action = QAction(text, self)
        action.triggered.connect(lambda _checked=False, s=slot: s())
        container.addAction(action)
        return action

    def _create_menus(self):
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu("文件")
        self._add_action(file_menu, "导入数据…", self.import_data)
        file_menu.addSeparator()
        self._add_action(file_menu, "导出影像/模型", self.export_result)
        self._add_action(file_menu, "批量导出DRR序列", self.batch_export_drr)
        file_menu.addSeparator()
        self._add_action(file_menu, "退出", self.close)

        view_menu = menu_bar.addMenu("视图")
        self._add_action(view_menu, "重置三视图", self.reset_slice_views)
        self._add_action(view_menu, "重置二维视图", self.reset_2d_view)
        self._add_action(view_menu, "重置三维视图", self.reset_3d_view)
        self._add_action(view_menu, "四视图布局", self.set_four_view)
        self._add_action(view_menu, "单视图最大化", self.set_single_view)

        tool_menu = menu_bar.addMenu("工具")
        self._add_action(tool_menu, "参数预设管理", self.manage_presets)
        self._add_action(tool_menu, "测量工具", self.enable_measure)
        tool_menu.addSeparator()
        self._add_action(tool_menu, "知识学习记录", self.open_knowledge_records)

    def _create_toolbar(self):
        toolbar = QToolBar("主工具栏", self)
        toolbar.setIconSize(QSize(24, 24))
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self._add_action(toolbar, "导入数据", self.import_data)
        toolbar.addSeparator()
        self._add_action(toolbar, "生成DRR", self.run_drr)
        self._add_action(toolbar, "三维重建", self.run_3d_recon)
        self._add_action(toolbar, "骨骼分割", self.run_bone_seg3d)
        toolbar.addSeparator()
        self._add_action(toolbar, "导出结果", self.export_result)
        toolbar.addSeparator()
        self._add_action(toolbar, "知识学习记录", self.open_knowledge_records)

    # ---------------------------- 中央多视图显示区 ----------------------------
    def _create_central_view(self):
        self.central_tabs = QTabWidget()

        # --- 三视图（横断/冠状/矢状）+ 三维 ---
        viewer = QWidget()
        viewer_layout = QVBoxLayout(viewer)
        viewer_layout.setContentsMargins(0, 0, 0, 0)
        viewer_layout.setSpacing(1)

        self.slice_axial = SliceView("axial", "横断面 Axial")
        self.slice_coronal = SliceView("coronal", "冠状面 Coronal")
        self.slice_sagittal = SliceView("sagittal", "矢状面 Sagittal")
        self.view_3d = MeshGraphicsView(self)
        self.slice_views = (self.slice_axial, self.slice_coronal, self.slice_sagittal)
        for view in self.slice_views:
            view.set_window(40.0, 400.0)

        for view in self.slice_views:
            view.sliceChanged.connect(self._on_slice_changed)
            view.positionClicked.connect(self._on_slice_clicked)
            view.rotationDelta.connect(self._on_crosshair_rotated)
            view.centerChanged.connect(self._on_slice_center_changed)
            view.offsetChanged.connect(self._on_slice_offset_changed)

        top_splitter = QSplitter(Qt.Orientation.Horizontal)
        top_splitter.addWidget(self._slice_panel(self.slice_axial))
        top_splitter.addWidget(self._slice_panel(self.slice_coronal))
        top_splitter.setSizes([500, 500])

        bottom_splitter = QSplitter(Qt.Orientation.Horizontal)
        bottom_splitter.addWidget(self._slice_panel(self.slice_sagittal))
        bottom_splitter.addWidget(self.view_3d)
        bottom_splitter.setSizes([500, 500])

        self.viewer_splitter = QSplitter(Qt.Orientation.Vertical)
        self.viewer_splitter.addWidget(top_splitter)
        self.viewer_splitter.addWidget(bottom_splitter)
        self.viewer_splitter.setSizes([500, 500])
        viewer_layout.addWidget(self.viewer_splitter)
        self._viewer_top_splitter = top_splitter
        self._viewer_bottom_splitter = bottom_splitter

        # --- DRR / 能谱二维视图 ---
        self.scene_2d = QGraphicsScene(self)
        self.view_2d = MeasureGraphicsView(self.scene_2d, self)
        self.view_2d.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.view_2d.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.view_2d.setFrameShape(QFrame.Shape.NoFrame)
        self.view_2d.setBackgroundBrush(QBrush(QColor(24, 26, 32)))

        drr_widget = QWidget()
        drr_layout = QVBoxLayout(drr_widget)
        drr_layout.setContentsMargins(0, 0, 0, 0)
        drr_layout.addWidget(self.view_2d)

        self.central_tabs.addTab(viewer, "三视图 / 三维")
        self.central_tabs.addTab(drr_widget, "DRR / 能谱")

        self.oblique_path_u = ObliqueView("path_u", self)
        self.oblique_path_v = ObliqueView("path_v", self)
        self.oblique_cross = ObliqueView("cross", self)
        self.oblique_views = (self.oblique_path_u, self.oblique_path_v,
                              self.oblique_cross)

        def oblique_panel(view, title):
            panel = QWidget()
            panel_layout = QVBoxLayout(panel)
            panel_layout.setContentsMargins(0, 0, 0, 0)
            panel_layout.setSpacing(2)
            panel_layout.addWidget(view, 1)
            label = QLabel(title)
            label.setStyleSheet("color: #c8ced8; padding: 2px 4px;")
            panel_layout.addWidget(label)
            view.info_label = label
            view.anglesChanged.connect(self._on_oblique_angles_changed)
            view.offsetChanged.connect(self._on_oblique_offset_changed)
            view.centerChanged.connect(self._on_oblique_center_changed)
            view.pointPicked.connect(self._on_path_point)
            return panel

        panel_u = oblique_panel(self.oblique_path_u, "沿路径 1（u–路径）")
        panel_v = oblique_panel(self.oblique_path_v, "沿路径 2（v–路径）")
        panel_cross = oblique_panel(self.oblique_cross, "垂直路径（截面）")

        top_split = QSplitter(Qt.Orientation.Horizontal)
        top_split.addWidget(panel_u)
        top_split.addWidget(panel_v)
        top_split.setSizes([500, 500])

        bottom_split = QSplitter(Qt.Orientation.Horizontal)
        bottom_split.addWidget(panel_cross)
        bottom_split.setSizes([1000])

        oblique_splitter = QSplitter(Qt.Orientation.Vertical)
        oblique_splitter.addWidget(top_split)
        oblique_splitter.addWidget(bottom_split)
        oblique_splitter.setSizes([500, 500])

        oblique_widget = QWidget()
        oblique_layout = QVBoxLayout(oblique_widget)
        oblique_layout.setContentsMargins(0, 0, 0, 0)
        oblique_layout.addWidget(oblique_splitter, 1)
        self.oblique_info_label = QLabel("路径 / 斜切三视图")
        self.oblique_info_label.setStyleSheet("color: #c8ced8; padding: 4px;")
        oblique_layout.addWidget(self.oblique_info_label)
        self.central_tabs.addTab(oblique_widget, "路径 / 斜切 MPR")

        self.setCentralWidget(self.central_tabs)

    def _slice_panel(self, view):
        """视图 + 右侧垂直拖拉条 + 下方层面文字。"""
        container = QWidget()
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)

        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(4)
        row_layout.addWidget(view, 1)

        slider = QSlider(Qt.Orientation.Vertical)
        slider.setInvertedAppearance(True)
        slider.setRange(0, 0)
        slider.setFixedWidth(18)
        slider.valueChanged.connect(
            lambda value, v=view: self._on_slice_slider_changed(v, value)
        )
        row_layout.addWidget(slider)

        outer.addWidget(row, 1)
        label = QLabel(view.title)
        label.setStyleSheet("color: #c8ced8; padding: 2px 4px;")
        label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        outer.addWidget(label)

        view.slice_slider = slider
        view.info_label = label
        return container

    def _refresh_slice_controls(self):
        for view in self.slice_views:
            slider = getattr(view, "slice_slider", None)
            label = getattr(view, "info_label", None)
            if view.oblique:
                if slider is not None:
                    slider.blockSignals(True)
                    slider.setRange(-150, 150)
                    slider.setValue(int(round(view.offset_mm)))
                    slider.blockSignals(False)
                if label is not None:
                    rx, ry, rz = euler_from_rotation(view.rotation)
                    label.setText(
                        "%s · 斜切 RX %.0f° RY %.0f° RZ %.0f° · 偏移 %d mm"
                        % (view.title, rx, ry, rz, int(round(view.offset_mm)))
                    )
            else:
                if slider is not None:
                    slider.blockSignals(True)
                    slider.setRange(0, max(view.max_index() - 1, 0))
                    slider.setValue(view.index)
                    slider.blockSignals(False)
                if label is not None:
                    label.setText(view.info_text())

    # ---------------------------- 三视图联动 ----------------------------
    def _postprocess_target(self):
        """返回三维后处理目标：(source_key, 体数据, 间距)。"""
        use_recon = (hasattr(self, "post_target_combo")
                     and self.post_target_combo.currentText() == "重建后数据")
        if use_recon and self.mpr_recon_volume is not None:
            spacing = self.mpr_recon_spacing or self.ct_spacing
            return "recon", self.mpr_recon_volume, spacing
        return "original", self.current_ct, self.ct_spacing

    def _using_recon_data(self):
        return (hasattr(self, "post_target_combo")
                and self.post_target_combo.currentText() == "重建后数据"
                and self.mpr_recon_volume is not None)

    def _denoise_applied_to(self, volume):
        """降噪开关打开且结果与当前体数据匹配时返回 True。"""
        return (self.denoise_enabled
                and self.denoised_volume is not None
                and volume is not None
                and self.denoise_source_volume is volume
                and self.denoised_volume.shape == volume.shape)

    def _active_volume(self):
        """三视图 / 三维渲染实际使用的体数据（应用降噪开关）。"""
        _, volume, spacing = self._postprocess_target()
        if self._denoise_applied_to(volume):
            return self.denoised_volume, spacing
        return volume, spacing

    def _mpr_volume(self):
        """返回 MPR 使用的体数据、间距与叠加分割。"""
        _, volume, spacing = self._postprocess_target()
        overlay = self.current_seg3d
        if self._denoise_applied_to(volume):
            volume = self.denoised_volume
        if overlay is not None and (volume is None
                                    or np.shape(overlay) != np.shape(volume)):
            overlay = None
        return volume, spacing, overlay

    def _default_slice_cursor(self):
        if self.current_ct is None:
            return None
        nz, ny, nx = self.current_ct.shape
        return (nz // 2, ny // 2, nx // 2)

    def _apply_slice_cursor(self):
        volume, _, _ = self._mpr_volume()
        if volume is None or self._slice_cursor is None:
            return
        z, y, x = self._slice_cursor
        for view, index in ((self.slice_axial, z),
                            (self.slice_coronal, y),
                            (self.slice_sagittal, x)):
            if not view.oblique:
                view.set_index(index, emit=False)
            view.set_cursor(self._slice_cursor)
        self._update_mpr_controls()
        self._refresh_slice_controls()
        self._update_oblique()

    def _update_slice_views(self, reset=False):
        """把当前 CT / 分割结果同步到三视图。"""
        volume, spacing, overlay = self._mpr_volume()
        if volume is None:
            for view in self.slice_views:
                view.update_data(None, spacing, None)
            self._slice_cursor = None
            self._refresh_slice_controls()
            self._update_oblique()
            return
        for view in self.slice_views:
            view.update_data(volume, spacing, overlay, reset=reset)
        if reset:
            self.mpr_rotation = np.eye(3)
            for view in self.slice_views:
                view.rotation = np.eye(3)
                view.display_rotation = np.eye(3)
                view.oblique = False
                view.oblique_center = None
                view.offset_mm = 0.0
                view.setVisible(True)
            self._sync_angle_sliders_from_rotation()
            self._update_carm_anatomy()
        if reset or self._slice_cursor is None:
            self._slice_cursor = self._default_slice_cursor()
        self._apply_slice_cursor()
        if reset:
            self._recenter_oblique_views()
        self.central_tabs.setCurrentIndex(0)

    def _set_slice_cursor(self, z, y, x):
        volume, spacing, _ = self._mpr_volume()
        if volume is None:
            return
        nz, ny, nx = volume.shape
        cursor = (int(np.clip(z, 0, nz - 1)),
                  int(np.clip(y, 0, ny - 1)),
                  int(np.clip(x, 0, nx - 1)))
        self._slice_cursor = cursor
        self._apply_slice_cursor()
        self.status_bar.showMessage(
            "光标位置 z=%d y=%d x=%d，CT 值 %.0f HU"
            % (cursor[0], cursor[1], cursor[2], float(volume[cursor]))
        )

    def _on_slice_changed(self, orientation, index):
        if self.current_ct is None:
            return
        cursor = self._slice_cursor or self._default_slice_cursor()
        z, y, x = cursor
        if orientation == "axial":
            z = index
        elif orientation == "coronal":
            y = index
        else:
            x = index
        self._set_slice_cursor(z, y, x)

    def _on_slice_clicked(self, z, y, x):
        self._set_slice_cursor(z, y, x)

    def _on_slice_slider_changed(self, view, value):
        if view.oblique:
            view.set_offset(value)
            self._refresh_slice_controls()
        else:
            view.set_index(value)

    def _on_slice_offset_changed(self, orientation, offset):
        view = next((v for v in self.slice_views
                     if v.orientation == orientation), None)
        if view is None:
            return
        slider = getattr(view, "slice_slider", None)
        if slider is not None:
            slider.blockSignals(True)
            slider.setValue(int(offset))
            slider.blockSignals(False)
        self._refresh_slice_controls()

    def _apply_rotation_to_main(self, reset_display=False):
        for view in self.slice_views:
            if reset_display:
                view.display_rotation = np.eye(3)
            view.set_rotation(self.mpr_rotation)
        self._refresh_slice_controls()

    def _sync_angle_sliders_from_rotation(self):
        if not hasattr(self, "oblique_rx_slider"):
            return
        rx, ry, rz = euler_from_rotation(self.mpr_rotation)
        for slider, value in ((self.oblique_rx_slider, rx),
                              (self.oblique_ry_slider, ry),
                              (self.oblique_rz_slider, rz)):
            slider.blockSignals(True)
            slider.setValue(int(round(value)))
            slider.blockSignals(False)

    def _on_crosshair_rotated(self, orientation, delta):
        plane = {"axial": "cross", "coronal": "path_u",
                 "sagittal": "path_v"}.get(orientation, "cross")
        active = next((v for v in self.slice_views
                       if v.orientation == orientation), None)
        # 图像行方向沿 +row_axis 后，屏幕转角与旋转方向的对应关系与原约定相反
        local_alpha = -float(delta) if plane == "path_u" else float(delta)
        if active is not None:
            if plane == "path_u":
                cancel = rotation_from_euler((0.0, -local_alpha, 0.0))
            elif plane == "path_v":
                cancel = rotation_from_euler((-local_alpha, 0.0, 0.0))
            else:
                cancel = rotation_from_euler((0.0, 0.0, -local_alpha))
            active.display_rotation = active.display_rotation @ cancel
        _, _, axis = oblique_axes_matrix(self.mpr_rotation, plane)
        self.mpr_rotation = (rotation_about_axis(axis, local_alpha)
                             @ self.mpr_rotation)
        self._apply_rotation_to_main()
        self._sync_angle_sliders_from_rotation()
        self._update_oblique()

    def _on_slice_center_changed(self, z, y, x):
        for view in self.slice_views:
            if view.oblique:
                view.offset_mm = 0.0
        self._set_slice_cursor(z, y, x)

    def _on_angle_sliders_changed(self, *_):
        if not hasattr(self, "oblique_rx_slider"):
            return
        self.mpr_rotation = rotation_from_euler(
            (self.oblique_rx_slider.value(),
             self.oblique_ry_slider.value(),
             self.oblique_rz_slider.value())
        )
        self._apply_rotation_to_main(reset_display=True)
        self._apply_slice_cursor()

    def _reset_mpr_rotation(self):
        if self.current_ct is None:
            self.status_bar.showMessage("还没有体数据，无法恢复正交方向")
            return
        self.mpr_rotation = np.eye(3)
        for view in self.slice_views:
            view.display_rotation = np.eye(3)
            view.offset_mm = 0.0
        self._sync_angle_sliders_from_rotation()
        self._apply_rotation_to_main()
        self._apply_slice_cursor()
        self.status_bar.showMessage("三视图已恢复正交方向（中心位置保持不变）")

    def reset_slice_views(self):
        if self.current_ct is None:
            self.status_bar.showMessage("还没有体数据，无法重置三视图")
            return
        self.mpr_rotation = np.eye(3)
        for view in self.slice_views:
            view.display_rotation = np.eye(3)
            view.offset_mm = 0.0
            view.set_rotation(self.mpr_rotation)
        self._sync_angle_sliders_from_rotation()
        self._slice_cursor = self._default_slice_cursor()
        self._apply_slice_cursor()
        self._recenter_oblique_views()
        self.central_tabs.setCurrentIndex(0)
        self.status_bar.showMessage("三视图已重置到中心层面（正交方向）")



    # ---------------------------- 左侧功能面板 ----------------------------
    def _create_left_dock(self):
        dock = QDockWidget("功能面板", self)
        dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        dock.setMinimumWidth(400)

        self.tab_widget = QTabWidget()
        self.tab_widget.addTab(self._tab_drr(), "DRR成像")
        self.tab_widget.addTab(self._tab_phantom(), "模体仿真")
        self.tab_widget.addTab(self._tab_spectrum(), "能谱仿真")
        self.tab_widget.addTab(self._tab_3d(), "三维重建")
        self.tab_widget.addTab(self._tab_postprocess(), "三维后处理")
        self.tab_widget.addTab(self._tab_mpr(), "MPR 多平面")

        dock.setWidget(self.tab_widget)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        self.left_dock = dock

    def _spin(self, minimum, maximum, value, suffix="", step=1.0, decimals=1):
        spin = QDoubleSpinBox()
        spin.setRange(float(minimum), float(maximum))
        spin.setValue(float(value))
        spin.setSingleStep(float(step))
        spin.setDecimals(int(decimals))
        if suffix:
            spin.setSuffix(suffix)
        return spin

    def _int_spin(self, minimum, maximum, value, suffix="", step=1):
        spin = QSpinBox()
        spin.setRange(int(minimum), int(maximum))
        spin.setValue(int(value))
        spin.setSingleStep(int(step))
        if suffix:
            spin.setSuffix(suffix)
        return spin

    # --- DRR成像选项卡 ---
    def _tab_drr(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        widget = QWidget()
        layout = QVBoxLayout(widget)

        geo_group = QGroupBox("成像几何参数")
        geo_layout = QVBoxLayout()
        self.ssd_spin = self._spin(300, 2000, 1000, " mm", 10.0, 0)
        geo_layout.addWidget(QLabel("源皮距 (SSD):"))
        geo_layout.addWidget(self.ssd_spin)
        self.sid_spin = self._spin(400, 2500, 1500, " mm", 10.0, 0)
        geo_layout.addWidget(QLabel("源像距 (SID):"))
        geo_layout.addWidget(self.sid_spin)
        self.angle_spin = self._spin(-180, 180, 0, " °", 1.0, 1)
        geo_layout.addWidget(QLabel("机架旋转角度:"))
        geo_layout.addWidget(self.angle_spin)

        detector_grid = QGridLayout()
        detector_grid.setHorizontalSpacing(6)
        self.detector_rx_spin = self._spin(-90, 90, 0, " °", 0.5, 1)
        self.detector_ry_spin = self._spin(-90, 90, 0, " °", 0.5, 1)
        self.detector_rz_spin = self._spin(-180, 180, 0, " °", 0.5, 1)
        detector_grid.addWidget(QLabel("探测器 RX:"), 0, 0)
        detector_grid.addWidget(self.detector_rx_spin, 0, 1)
        detector_grid.addWidget(QLabel("探测器 RY:"), 1, 0)
        detector_grid.addWidget(self.detector_ry_spin, 1, 1)
        detector_grid.addWidget(QLabel("探测器 RZ:"), 2, 0)
        detector_grid.addWidget(self.detector_rz_spin, 2, 1)
        geo_layout.addLayout(detector_grid)
        geo_group.setLayout(geo_layout)
        layout.addWidget(geo_group)

        img_group = QGroupBox("图像参数")
        img_layout = QVBoxLayout()

        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("输出宽:"))
        self.drr_width_spin = self._int_spin(64, 4096, 512, " px", 16)
        size_row.addWidget(self.drr_width_spin)
        size_row.addWidget(QLabel("高:"))
        self.drr_height_spin = self._int_spin(64, 4096, 512, " px", 16)
        size_row.addWidget(self.drr_height_spin)
        img_layout.addLayout(size_row)

        spacing_row = QHBoxLayout()
        spacing_row.addWidget(QLabel("像素间距 X:"))
        self.drr_pixel_x_spin = self._spin(0.02, 5.0, 0.3, " mm", 0.01, 3)
        spacing_row.addWidget(self.drr_pixel_x_spin)
        spacing_row.addWidget(QLabel("Y:"))
        self.drr_pixel_y_spin = self._spin(0.02, 5.0, 0.3, " mm", 0.01, 3)
        spacing_row.addWidget(self.drr_pixel_y_spin)
        img_layout.addLayout(spacing_row)

        offset_row = QHBoxLayout()
        offset_row.addWidget(QLabel("探测器偏移 X:"))
        self.drr_offset_x_spin = self._spin(-500, 500, 0, " mm", 1.0, 1)
        offset_row.addWidget(self.drr_offset_x_spin)
        offset_row.addWidget(QLabel("Y:"))
        self.drr_offset_y_spin = self._spin(-500, 500, 0, " mm", 1.0, 1)
        offset_row.addWidget(self.drr_offset_y_spin)
        img_layout.addLayout(offset_row)

        self.drr_auto_spacing_check = QCheckBox("自动像素间距")
        self.drr_auto_spacing_check.setChecked(True)
        self.drr_auto_spacing_check.toggled.connect(self._update_drr_spacing_enabled)
        img_layout.addWidget(self.drr_auto_spacing_check)
        self._update_drr_spacing_enabled(True)

        self.angle_count_spin = QSpinBox()
        self.angle_count_spin.setRange(3, 360)
        self.angle_count_spin.setValue(60)
        self.angle_count_spin.setSuffix(" 张")
        img_layout.addWidget(QLabel("批量角度数:"))
        img_layout.addWidget(self.angle_count_spin)
        img_group.setLayout(img_layout)
        layout.addWidget(img_group)

        btn_drr = QPushButton("生成 DRR 影像")
        btn_drr.setStyleSheet("QPushButton { padding: 10px; font-weight: bold; }")
        btn_drr.clicked.connect(self.run_drr)
        layout.addWidget(btn_drr)

        btn_batch = QPushButton("批量生成角度序列")
        btn_batch.clicked.connect(self.batch_drr)
        layout.addWidget(btn_batch)

        seg_group = QGroupBox("二维分割")
        seg_layout = QVBoxLayout()
        self.seg2d_method_combo = QComboBox()
        self.seg2d_method_combo.addItems(
            ["阈值分割", "区域生长", "深度学习模型", "手动勾画"])
        seg_layout.addWidget(QLabel("二维分割算法:"))
        seg_layout.addWidget(self.seg2d_method_combo)
        btn_seg2d = QPushButton("执行二维分割")
        btn_seg2d.clicked.connect(self.run_bone_seg2d)
        seg_layout.addWidget(btn_seg2d)
        btn_refine2d = QPushButton("二维分割结果后处理")
        btn_refine2d.clicked.connect(self.refine_segment2d)
        seg_layout.addWidget(btn_refine2d)
        seg_group.setLayout(seg_layout)
        layout.addWidget(seg_group)

        layout.addStretch()
        scroll.setWidget(widget)
        return scroll

    # --- 模体仿真选项卡 ---
    def _tab_phantom(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        phantom_group = QGroupBox("模体类型")
        phantom_layout = QVBoxLayout()
        self.phantom_combo = QComboBox()
        self.phantom_combo.addItems([
            "Shepp-Logan 头部模体", "Catphan 质控模体",
            "数字骨盆模体", "均匀水模体", "自定义模体",
        ])
        phantom_layout.addWidget(self.phantom_combo)
        phantom_group.setLayout(phantom_layout)
        layout.addWidget(phantom_group)

        param_group = QGroupBox("模体参数（可自行输入）")
        param_layout = QVBoxLayout()

        self.phantom_size_spin = self._spin(60, 800, 200, " mm", 10.0, 0)
        param_layout.addWidget(QLabel("视场 FOV（体数据覆盖范围）:"))
        param_layout.addWidget(self.phantom_size_spin)

        geometry_grid = QGridLayout()
        geometry_grid.setHorizontalSpacing(6)
        self.phantom_dx_spin = self._spin(20, 600, 160, " mm", 5.0, 1)
        self.phantom_dy_spin = self._spin(20, 600, 140, " mm", 5.0, 1)
        self.phantom_dz_spin = self._spin(20, 600, 180, " mm", 5.0, 1)
        self.phantom_rotation_spin = self._spin(-180, 180, 0, " °", 1.0, 1)
        self.phantom_feature_spin = self._spin(2, 300, 30, " mm", 1.0, 1)
        geometry_grid.addWidget(QLabel("左右径 X:"), 0, 0)
        geometry_grid.addWidget(self.phantom_dx_spin, 0, 1)
        geometry_grid.addWidget(QLabel("前后径 Y:"), 1, 0)
        geometry_grid.addWidget(self.phantom_dy_spin, 1, 1)
        geometry_grid.addWidget(QLabel("高度 Z:"), 2, 0)
        geometry_grid.addWidget(self.phantom_dz_spin, 2, 1)
        geometry_grid.addWidget(QLabel("旋转角:"), 3, 0)
        geometry_grid.addWidget(self.phantom_rotation_spin, 3, 1)
        geometry_grid.addWidget(QLabel("内部结构尺寸:"), 4, 0)
        geometry_grid.addWidget(self.phantom_feature_spin, 4, 1)
        param_layout.addLayout(geometry_grid)

        tissue_grid = QGridLayout()
        tissue_grid.setHorizontalSpacing(6)
        self.phantom_bone_spin = self._spin(-1000, 3000, 1000, " HU", 10.0, 0)
        self.phantom_soft_spin = self._spin(-1000, 1000, 40, " HU", 10.0, 0)
        tissue_grid.addWidget(QLabel("骨 HU:"), 0, 0)
        tissue_grid.addWidget(self.phantom_bone_spin, 0, 1)
        tissue_grid.addWidget(QLabel("软组织 HU:"), 1, 0)
        tissue_grid.addWidget(self.phantom_soft_spin, 1, 1)
        param_layout.addLayout(tissue_grid)

        resolution_row = QHBoxLayout()
        resolution_row.addWidget(QLabel("体素分辨率 X/Y/Z:"))
        self.phantom_nx_spin = self._int_spin(16, 512, 128, "", 16)
        self.phantom_ny_spin = self._int_spin(16, 512, 128, "", 16)
        self.phantom_nz_spin = self._int_spin(16, 512, 128, "", 16)
        for spin in (self.phantom_nx_spin, self.phantom_ny_spin,
                     self.phantom_nz_spin):
            spin.setMaximumWidth(76)
            resolution_row.addWidget(spin)
        param_layout.addLayout(resolution_row)

        param_group.setLayout(param_layout)
        layout.addWidget(param_group)

        btn_gen = QPushButton("生成数字模体")
        btn_gen.setStyleSheet("QPushButton { padding: 10px; font-weight: bold; }")
        btn_gen.clicked.connect(self.generate_phantom)
        layout.addWidget(btn_gen)

        layout.addStretch()
        return widget

    # --- 能谱仿真选项卡 ---
    def _tab_spectrum(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        spec_group = QGroupBox("X射线能谱参数")
        spec_layout = QVBoxLayout()
        self.kv_spin = self._spin(40, 150, 80, " kVp", 5.0, 0)
        spec_layout.addWidget(QLabel("管电压:"))
        spec_layout.addWidget(self.kv_spin)

        self.filter_combo = QComboBox()
        self.filter_combo.addItems(list(_FILTER_MATERIALS.keys()))
        self.filter_combo.setCurrentText("无滤过")
        spec_layout.addWidget(QLabel("附加滤过材料:"))
        spec_layout.addWidget(self.filter_combo)

        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("滤过厚度:"))
        self.filter_thickness_spin = self._spin(0.0, 50.0, 1.0, " mm", 0.1, 2)
        filter_row.addWidget(self.filter_thickness_spin)
        spec_layout.addLayout(filter_row)
        self.filter_info_label = QLabel("固有滤过 2.5 mm Al + 附加 铝 1.0 mm")
        self.filter_info_label.setStyleSheet("color: #788;")
        self.filter_info_label.setWordWrap(True)
        spec_layout.addWidget(self.filter_info_label)
        self.filter_combo.currentTextChanged.connect(self._update_filter_info)
        self.filter_thickness_spin.valueChanged.connect(self._update_filter_info)
        self._update_filter_info()
        spec_group.setLayout(spec_layout)
        layout.addWidget(spec_group)

        btn_spec = QPushButton("生成能谱曲线")
        btn_spec.clicked.connect(self.generate_spectrum)
        layout.addWidget(btn_spec)

        btn_spec_drr = QPushButton("能谱DRR成像")
        btn_spec_drr.setStyleSheet("QPushButton { padding: 10px; font-weight: bold; }")
        btn_spec_drr.clicked.connect(self.run_spectral_drr)
        layout.addWidget(btn_spec_drr)

        layout.addStretch()
        return widget



    # --- 三维后处理选项卡 ---
    def _tab_postprocess(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        widget = QWidget()
        layout = QVBoxLayout(widget)

        target_group = QGroupBox("处理对象")
        target_layout = QVBoxLayout()
        target_layout.addWidget(
            QLabel("降噪 / 三维分割 / 螺钉识别的输入数据："))
        self.post_target_combo = QComboBox()
        self.post_target_combo.addItems(["原始/导入数据", "重建后数据"])
        target_layout.addWidget(self.post_target_combo)
        self.post_target_hint = QLabel("")
        self.post_target_hint.setWordWrap(True)
        self.post_target_hint.setStyleSheet("color: #788;")
        target_layout.addWidget(self.post_target_hint)
        target_group.setLayout(target_layout)
        layout.addWidget(target_group)

        denoise_group = QGroupBox("降噪")
        denoise_layout = QVBoxLayout()
        self.denoise_enable_check = QCheckBox("启用降噪")
        self.denoise_enable_check.toggled.connect(self._on_denoise_toggled)
        denoise_layout.addWidget(self.denoise_enable_check)
        denoise_layout.addWidget(QLabel("降噪算法:"))
        self.denoise_combo = QComboBox()
        self.denoise_combo.addItems(DENOISE_METHODS)
        denoise_layout.addWidget(self.denoise_combo)
        self.denoise_param_container = QWidget()
        self.denoise_param_layout = QFormLayout(self.denoise_param_container)
        self.denoise_param_layout.setContentsMargins(0, 0, 0, 0)
        self.denoise_param_layout.setLabelAlignment(
            Qt.AlignmentFlag.AlignRight)
        denoise_layout.addWidget(self.denoise_param_container)
        btn_denoise = QPushButton("执行降噪")
        btn_denoise.setStyleSheet(
            "QPushButton { padding: 8px; font-weight: bold; }")
        btn_denoise.clicked.connect(self.run_denoise)
        denoise_layout.addWidget(btn_denoise)
        btn_clear_denoise = QPushButton("恢复原数据（清除降噪结果）")
        btn_clear_denoise.clicked.connect(self.clear_denoise)
        denoise_layout.addWidget(btn_clear_denoise)
        self.denoise_status_label = QLabel("当前：未执行降噪")
        self.denoise_status_label.setWordWrap(True)
        self.denoise_status_label.setStyleSheet("color: #788;")
        denoise_layout.addWidget(self.denoise_status_label)
        denoise_group.setLayout(denoise_layout)
        layout.addWidget(denoise_group)

        seg_group = QGroupBox("三维分割")
        seg_layout = QVBoxLayout()
        self.seg3d_method_combo = QComboBox()
        self.seg3d_method_combo.addItems(
            ["阈值分割", "区域生长", "深度学习模型", "手动勾画"])
        seg_layout.addWidget(QLabel("三维分割算法:"))
        seg_layout.addWidget(self.seg3d_method_combo)
        self.thresh3d_min = self._spin(-1000, 3000, 200, " HU", 10.0, 0)
        seg_layout.addWidget(QLabel("骨阈值下限:"))
        seg_layout.addWidget(self.thresh3d_min)
        btn_seg3d = QPushButton("执行三维分割")
        btn_seg3d.setStyleSheet(
            "QPushButton { padding: 8px; font-weight: bold; }")
        btn_seg3d.clicked.connect(self.run_bone_seg3d)
        seg_layout.addWidget(btn_seg3d)
        btn_refine3d = QPushButton("三维分割结果后处理")
        btn_refine3d.clicked.connect(self.refine_segment3d)
        seg_layout.addWidget(btn_refine3d)
        seg_group.setLayout(seg_layout)
        layout.addWidget(seg_group)

        screw_group = QGroupBox("螺钉识别")
        screw_layout = QVBoxLayout()
        self.screw_method_combo = QComboBox()
        self.screw_method_combo.addItems(list(SCREW_METHODS))
        screw_layout.addWidget(QLabel("识别方法:"))
        screw_layout.addWidget(self.screw_method_combo)
        self.screw_threshold_spin = self._spin(-1000, 5000, 800, " HU", 10.0, 0)
        screw_layout.addWidget(QLabel("金属阈值:"))
        screw_layout.addWidget(self.screw_threshold_spin)
        self.screw_min_length_spin = self._spin(1.0, 200.0, 10.0, " mm", 1.0, 1)
        screw_layout.addWidget(QLabel("螺钉最小长度:"))
        screw_layout.addWidget(self.screw_min_length_spin)
        btn_screw = QPushButton("执行螺钉识别")
        btn_screw.setStyleSheet(
            "QPushButton { padding: 8px; font-weight: bold; }")
        btn_screw.clicked.connect(self.run_screw_detection)
        screw_layout.addWidget(btn_screw)
        screw_group.setLayout(screw_layout)
        layout.addWidget(screw_group)

        layout.addStretch()
        self.denoise_combo.currentTextChanged.connect(
            self._rebuild_denoise_param_widgets)
        self.post_target_combo.currentTextChanged.connect(
            self._on_post_target_changed)
        self._rebuild_denoise_param_widgets()
        self._update_post_target_hint()
        self._update_denoise_status()

        scroll.setWidget(widget)
        return scroll

    # --- 三维后处理：降噪参数与状态 ---
    def _on_post_target_changed(self, *_):
        self._update_post_target_hint()
        self._update_denoise_status()
        if self.current_ct is not None:
            self._update_slice_views(reset=True)

    def _update_post_target_hint(self):
        if not hasattr(self, "post_target_hint"):
            return
        source, volume, spacing = self._postprocess_target()
        if volume is None:
            if source == "recon":
                self.post_target_hint.setText("当前没有重建后数据")
            else:
                self.post_target_hint.setText("当前没有体数据")
            return
        name = "重建后数据" if source == "recon" else "原始/导入数据"
        self.post_target_hint.setText(
            "当前使用%s：%d×%d×%d，体素 %.2f×%.2f×%.2f mm"
            % (name, volume.shape[2], volume.shape[1], volume.shape[0],
               spacing[2], spacing[1], spacing[0]))

    # --- 三维重建选项卡 ---
    def _tab_3d(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # 0) 校准参数：按 CALIBRATION_ITEMS 动态生成（空气校准、几何校准等）
        calibration_group = QGroupBox("校准参数")
        calibration_layout = QVBoxLayout()
        calibration_layout.addWidget(QLabel("校准项:"))
        self.calibration_combo = QComboBox()
        for item in CALIBRATION_ITEMS:
            self.calibration_combo.addItem(item["label"], item["key"])
        calibration_layout.addWidget(self.calibration_combo)
        self.calibration_param_container = QWidget()
        self.calibration_param_layout = QFormLayout(
            self.calibration_param_container)
        self.calibration_param_layout.setContentsMargins(0, 0, 0, 0)
        self.calibration_param_layout.setLabelAlignment(
            Qt.AlignmentFlag.AlignRight)
        calibration_layout.addWidget(self.calibration_param_container)
        btn_calibration = QPushButton("执行校准")
        btn_calibration.setStyleSheet(
            "QPushButton { padding: 8px; font-weight: bold; }")
        btn_calibration.clicked.connect(self.run_calibration)
        calibration_layout.addWidget(btn_calibration)
        calibration_group.setLayout(calibration_layout)
        layout.addWidget(calibration_group)
        self.calibration_combo.currentIndexChanged.connect(
            self._rebuild_calibration_params)
        self._rebuild_calibration_params()

        # 1) 重建参数：FDK 锥形束参数 + 输出网格
        recon_group = QGroupBox("重建参数")
        recon_layout = QVBoxLayout()

        self.fdk_kernel_combo = QComboBox()
        self.fdk_kernel_combo.addItems(FDK_FILTER_KERNELS)
        recon_layout.addWidget(QLabel("滤波核:"))
        recon_layout.addWidget(self.fdk_kernel_combo)

        self.fdk_scan_combo = QComboBox()
        self.fdk_scan_combo.addItems(FDK_SCAN_MODES)
        self.fdk_scan_combo.setCurrentText(FDK_SCAN_MODES[1])
        recon_layout.addWidget(QLabel("扫描模式:"))
        recon_layout.addWidget(self.fdk_scan_combo)

        self.fdk_mar_check = QCheckBox("开启 MAR")
        recon_layout.addWidget(self.fdk_mar_check)

        self.recon_limit_spin = self._int_spin(16, 4096, 128, " 体素", 16)
        recon_layout.addWidget(QLabel("重建体素上限:"))
        recon_layout.addWidget(self.recon_limit_spin)

        self.recon_shape_edit = QLineEdit("")
        self.recon_shape_edit.setPlaceholderText("X×Y×Z，留空=原始分辨率")
        recon_layout.addWidget(QLabel("输出分辨率 X×Y×Z:"))
        recon_layout.addWidget(self.recon_shape_edit)

        self.recon_spacing_edit = QLineEdit("")
        self.recon_spacing_edit.setPlaceholderText("X×Y×Z mm，留空=原始间距")
        recon_layout.addWidget(QLabel("输出体素间距 X×Y×Z (mm):"))
        recon_layout.addWidget(self.recon_spacing_edit)

        fdk_button = QPushButton("执行 FDK 重建")
        fdk_button.setStyleSheet("QPushButton { padding: 8px; font-weight: bold; }")
        fdk_button.clicked.connect(self.run_fdk_reconstruct)
        recon_layout.addWidget(fdk_button)
        recon_group.setLayout(recon_layout)
        layout.addWidget(recon_group)

        # 2) 三维渲染参数：渲染方式、表面提取、窗宽窗位
        render_group = QGroupBox("三维渲染参数")
        render_layout = QVBoxLayout()

        self.recon_method = QComboBox()
        self.recon_method.addItems([
            "体渲染 (Volume)",
            "面绘制 (Marching Cubes)",
            "体绘制 (MIP)",
        ])
        render_layout.addWidget(QLabel("渲染方式:"))
        render_layout.addWidget(self.recon_method)

        self.recon_thresh = self._spin(-1000, 3000, 200, " HU", 10.0, 0)
        render_layout.addWidget(QLabel("等值面 / 骨阈值:"))
        render_layout.addWidget(self.recon_thresh)

        window_group = QGroupBox("窗宽 / 窗位")
        window_layout = QVBoxLayout()
        self.window_preset_combo = QComboBox()
        self.window_preset_combo.addItems(["组织窗", "骨窗", "肺窗", "自定义"])
        self.window_preset_combo.setCurrentText("组织窗")
        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("窗口选择"))
        preset_row.addWidget(self.window_preset_combo, 1)
        window_layout.addLayout(preset_row)
        self.mpr_window_spin = QSlider(Qt.Orientation.Horizontal)
        self.mpr_window_spin.setRange(10, 4000)
        self.mpr_window_spin.setValue(400)
        self.mpr_window_label = QLabel("窗宽: 400 HU")
        row = QHBoxLayout()
        row.addWidget(QLabel("窗宽"))
        row.addWidget(self.mpr_window_spin, 1)
        row.addWidget(self.mpr_window_label)
        window_layout.addLayout(row)

        self.mpr_level_spin = QSlider(Qt.Orientation.Horizontal)
        self.mpr_level_spin.setRange(-1000, 3000)
        self.mpr_level_spin.setValue(40)
        self.mpr_level_label = QLabel("窗位: 40 HU")
        row = QHBoxLayout()
        row.addWidget(QLabel("窗位"))
        row.addWidget(self.mpr_level_spin, 1)
        row.addWidget(self.mpr_level_label)
        window_layout.addLayout(row)
        window_group.setLayout(window_layout)
        render_layout.addWidget(window_group)

        self.smooth_check = QCheckBox("启用表面平滑")
        self.smooth_check.setChecked(True)
        render_layout.addWidget(self.smooth_check)
        self.recon_solid_check = QCheckBox("闭合内部空腔")
        self.recon_solid_check.setChecked(True)
        self.recon_solid_check.setToolTip(
            "填充封闭的骨内空腔后再做高斯平滑，得到连续的单层外表面，"
            "避免颅骨薄壳的内外表面交错产生条纹。")
        render_layout.addWidget(self.recon_solid_check)

        btn_recon = QPushButton("执行三维渲染")
        btn_recon.setStyleSheet("QPushButton { padding: 10px; font-weight: bold; }")
        btn_recon.clicked.connect(self.run_3d_recon)
        render_layout.addWidget(btn_recon)
        render_group.setLayout(render_layout)
        layout.addWidget(render_group)

        self.mpr_window_spin.valueChanged.connect(self._on_window_slider_changed)
        self.mpr_level_spin.valueChanged.connect(self._on_window_slider_changed)
        self.window_preset_combo.currentTextChanged.connect(
            self._on_window_preset_changed)

        layout.addStretch()
        scroll.setWidget(widget)
        return scroll

    # --- MPR 多平面选项卡 ---
    def _tab_mpr(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        nav_group = QGroupBox("MPR 层号定位")
        nav_layout = QVBoxLayout()
        self.mpr_axial_spin = self._int_spin(0, 9999, 0, "", 1)
        self.mpr_coronal_spin = self._int_spin(0, 9999, 0, "", 1)
        self.mpr_sagittal_spin = self._int_spin(0, 9999, 0, "", 1)
        for text, spin in (("横断面 Z:", self.mpr_axial_spin),
                           ("冠状面 Y:", self.mpr_coronal_spin),
                           ("矢状面 X:", self.mpr_sagittal_spin)):
            row = QHBoxLayout()
            row.addWidget(QLabel(text))
            row.addWidget(spin)
            nav_layout.addLayout(row)
        nav_group.setLayout(nav_layout)
        layout.addWidget(nav_group)

        oblique_group = QGroupBox("任意角度斜切面")
        oblique_layout = QVBoxLayout()
        reset_rotation_button = QPushButton("恢复正交方向")
        reset_rotation_button.clicked.connect(self._reset_mpr_rotation)
        oblique_layout.addWidget(reset_rotation_button)
        self.oblique_rx_slider = QSlider(Qt.Orientation.Horizontal)
        self.oblique_ry_slider = QSlider(Qt.Orientation.Horizontal)
        self.oblique_rz_slider = QSlider(Qt.Orientation.Horizontal)
        self.oblique_rx_label = QLabel("RX: 0°")
        self.oblique_ry_label = QLabel("RY: 0°")
        self.oblique_rz_label = QLabel("RZ: 0°")
        for name, slider, label in (
            ("RX", self.oblique_rx_slider, self.oblique_rx_label),
            ("RY", self.oblique_ry_slider, self.oblique_ry_label),
            ("RZ", self.oblique_rz_slider, self.oblique_rz_label),
        ):
            slider.setRange(-90, 90)
            slider.setValue(0)
            row = QHBoxLayout()
            row.addWidget(QLabel(name))
            row.addWidget(slider, 1)
            row.addWidget(label)
            oblique_layout.addLayout(row)
        self.oblique_rz_slider.setRange(-180, 180)

        self.oblique_offset_slider = QSlider(Qt.Orientation.Horizontal)
        self.oblique_offset_slider.setRange(-150, 150)
        self.oblique_offset_slider.setValue(0)
        self.oblique_offset_label = QLabel("偏移: 0 mm")
        row = QHBoxLayout()
        row.addWidget(QLabel("偏移"))
        row.addWidget(self.oblique_offset_slider, 1)
        row.addWidget(self.oblique_offset_label)
        oblique_layout.addLayout(row)

        self.path_pick_button = QPushButton("路径拾取")
        self.path_pick_button.setCheckable(True)
        self.path_pick_button.toggled.connect(self._set_path_pick_mode)
        oblique_layout.addWidget(self.path_pick_button)

        self.path_info_label = QLabel("路径点：未设置")
        self.path_info_label.setStyleSheet("color: #888;")
        oblique_layout.addWidget(self.path_info_label)

        self.path_clear_button = QPushButton("清除路径点")
        self.path_clear_button.clicked.connect(self._clear_path_points)
        oblique_layout.addWidget(self.path_clear_button)

        self.recenter_oblique_button = QPushButton("斜切视图重新居中")
        self.recenter_oblique_button.clicked.connect(
            self._recenter_oblique_views)
        oblique_layout.addWidget(self.recenter_oblique_button)

        btn_oblique = QPushButton("查看路径 / 斜切三视图")
        btn_oblique.clicked.connect(
            lambda: self.central_tabs.setCurrentIndex(2)
        )
        oblique_layout.addWidget(btn_oblique)
        oblique_group.setLayout(oblique_layout)
        layout.addWidget(oblique_group)

        btn_reset = QPushButton("MPR 重置到中心")
        btn_reset.clicked.connect(self.reset_slice_views)
        layout.addWidget(btn_reset)

        layout.addStretch()

        for spin in (self.mpr_axial_spin, self.mpr_coronal_spin,
                     self.mpr_sagittal_spin):
            spin.valueChanged.connect(self._on_mpr_spin_changed)
        for slider in (self.oblique_rx_slider, self.oblique_ry_slider,
                       self.oblique_rz_slider):
            slider.valueChanged.connect(self._on_angle_sliders_changed)
        self.oblique_offset_slider.valueChanged.connect(self._update_oblique)
        self._apply_mpr_window()
        self._update_oblique()
        return widget

    # ---------------------------- 右侧层管理器 ----------------------------
    def _create_right_dock(self):
        dock = QDockWidget("图层管理", self)
        dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        dock.setMinimumWidth(260)

        self.layer_list = QListWidget()
        dock.setWidget(self.layer_list)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self.right_dock = dock

        self.carm_dock = QDockWidget("C臂几何", self)
        self.carm_dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea)
        self.carm_dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable)
        self.carm_dock.setMinimumHeight(260)
        self.carm_view = CArmView()
        self.carm_dock.setWidget(self.carm_view)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.carm_dock)
        self.splitDockWidget(self.right_dock, self.carm_dock,
                             Qt.Orientation.Vertical)
        self.resizeDocks([self.right_dock, self.carm_dock], [220, 380],
                         Qt.Orientation.Vertical)
        self.resizeDocks([self.right_dock, self.carm_dock], [300, 300],
                         Qt.Orientation.Horizontal)

    def _update_carm(self, *_):
        if hasattr(self, "carm_view"):
            self.carm_view.update_geometry(self.ssd_spin.value(),
                                           self.sid_spin.value(),
                                           self.angle_spin.value(),
                                           self.detector_rx_spin.value(),
                                           self.detector_ry_spin.value(),
                                           self.detector_rz_spin.value())

    def _update_carm_anatomy(self):
        if not hasattr(self, "carm_view"):
            return
        if self.current_ct is None:
            self.carm_view.set_anatomy_mesh(None, None)
            return
        try:
            verts, faces, _ = marching_cubes_mesh(
                self.current_ct, self.ct_spacing,
                float(self.recon_thresh.value()),
                max_dim=64, smooth=True, solidify=True,
            )
        except Exception:
            self.carm_view.set_anatomy_mesh(None, None)
            return
        self.carm_view.set_anatomy_mesh(verts, faces)

    def _on_mpr_spin_changed(self, *_):
        if self.current_ct is None:
            return
        self._set_slice_cursor(self.mpr_axial_spin.value(),
                               self.mpr_coronal_spin.value(),
                               self.mpr_sagittal_spin.value())

    def _window_presets(self):
        return {
            "组织窗": (40, 400),
            "骨窗": (500, 2000),
            "肺窗": (-600, 1500),
        }

    def _sync_window_preset(self):
        if not hasattr(self, "window_preset_combo"):
            return
        center = int(self.mpr_level_spin.value())
        width = int(self.mpr_window_spin.value())
        matched = "自定义"
        for name, (preset_center, preset_width) in self._window_presets().items():
            if center == preset_center and width == preset_width:
                matched = name
                break
        if self.window_preset_combo.currentText() != matched:
            self.window_preset_combo.blockSignals(True)
            self.window_preset_combo.setCurrentText(matched)
            self.window_preset_combo.blockSignals(False)

    def _on_window_slider_changed(self, *_):
        self._sync_window_preset()
        self._apply_mpr_window()

    def _on_window_preset_changed(self, text):
        presets = self._window_presets()
        if text not in presets:
            return
        center, width = presets[text]
        for slider, value in ((self.mpr_level_spin, center),
                              (self.mpr_window_spin, width)):
            slider.blockSignals(True)
            slider.setValue(int(value))
            slider.blockSignals(False)
        self._apply_mpr_window()

    def _apply_mpr_window(self, *_):
        if not hasattr(self, "mpr_window_spin"):
            return
        center = float(self.mpr_level_spin.value())
        width = max(float(self.mpr_window_spin.value()), 1.0)
        if hasattr(self, "mpr_window_label"):
            self.mpr_window_label.setText("窗宽: %d HU" % int(width))
            self.mpr_level_label.setText("窗位: %d HU" % int(center))
        for view in self.slice_views:
            view.set_window(center, width)
        if hasattr(self, "oblique_views"):
            for view in self.oblique_views:
                view.set_window(center, width)
        if (hasattr(self, "view_3d") and self.view_3d.volume is not None):
            self.view_3d.set_volume_window(center, width)
        self._update_oblique()

    def _on_oblique_angles_changed(self, rx, ry, rz):
        for slider, value in ((self.oblique_rx_slider, rx),
                              (self.oblique_ry_slider, ry),
                              (self.oblique_rz_slider, rz)):
            slider.blockSignals(True)
            slider.setValue(int(value))
            slider.blockSignals(False)
        self._update_oblique()

    def _on_oblique_offset_changed(self, offset):
        self.oblique_offset_slider.blockSignals(True)
        self.oblique_offset_slider.setValue(int(offset))
        self.oblique_offset_slider.blockSignals(False)
        self._update_oblique()

    def _update_oblique(self, *_):
        if not hasattr(self, "oblique_views"):
            return
        if not hasattr(self, "oblique_rx_slider"):
            return
        volume, spacing, _ = self._mpr_volume()
        if volume is None:
            for view in self.oblique_views:
                view.clear()
            if hasattr(self, "oblique_info_label"):
                self.oblique_info_label.setText("路径 / 斜切三视图：等待数据…")
            return
        cursor = self._slice_cursor or self._default_slice_cursor()
        angles = (self.oblique_rx_slider.value(),
                  self.oblique_ry_slider.value(),
                  self.oblique_rz_slider.value())
        offset = self.oblique_offset_slider.value()
        window = (self.mpr_level_spin.value(), self.mpr_window_spin.value())
        for view in self.oblique_views:
            view.set_data(volume, spacing, cursor, angles, offset, window)

        titles = ("沿路径 1", "沿路径 2", "垂直路径")
        for view, title in zip(self.oblique_views, titles):
            if hasattr(view, "info_label"):
                view.info_label.setText(
                    "%s   RX %d°  RY %d°  RZ %d°"
                    % (title, angles[0], angles[1], angles[2])
                )
        if hasattr(self, "oblique_rx_label"):
            self.oblique_rx_label.setText("RX: %d°" % angles[0])
            self.oblique_ry_label.setText("RY: %d°" % angles[1])
            self.oblique_rz_label.setText("RZ: %d°" % angles[2])
            self.oblique_offset_label.setText("偏移: %d mm" % offset)
            self.oblique_info_label.setText(
                "斜切三视图  RX %d°  RY %d°  RZ %d°  偏移 %d mm  "
                "中心 (z=%d, y=%d, x=%d)"
                % (angles[0], angles[1], angles[2], offset,
                   cursor[0], cursor[1], cursor[2])
            )

    def _on_oblique_center_changed(self, z, y, x):
        self._set_slice_cursor(z, y, x)

    def _set_path_pick_mode(self, enabled=True, *_):
        self._path_pick_mode = bool(enabled)
        self._path_points = []
        for view in self.oblique_views:
            view.set_pick_enabled(enabled)
        if enabled:
            self.central_tabs.setCurrentIndex(2)
            if hasattr(self, "path_info_label"):
                self.path_info_label.setText("路径拾取：请点击起点 A")
            self.status_bar.showMessage("路径拾取：在斜切三视图中点击路径起点 A")
        elif hasattr(self, "path_info_label"):
            self.path_info_label.setText("路径点：未设置")

    def _on_path_point(self, z, y, x):
        if not self._path_pick_mode:
            return
        self._path_points.append((z, y, x))
        if len(self._path_points) == 1:
            if hasattr(self, "path_info_label"):
                self.path_info_label.setText(
                    "路径点：A=(%d, %d, %d)，请点击终点 B" % (z, y, x)
                )
            self.status_bar.showMessage("起点 A 已设置，请点击路径终点 B")
            return
        a, b = self._path_points[-2], self._path_points[-1]
        if hasattr(self, "path_info_label"):
            self.path_info_label.setText(
                "路径点：A=(%d, %d, %d)  B=(%d, %d, %d)" % (a + b)
            )
        self._align_to_path()

    def _clear_path_points(self, *_):
        self._path_points = []
        self._path_pick_mode = False
        if hasattr(self, "oblique_views"):
            for view in self.oblique_views:
                view.set_pick_enabled(False)
        if hasattr(self, "path_pick_button"):
            self.path_pick_button.blockSignals(True)
            self.path_pick_button.setChecked(False)
            self.path_pick_button.blockSignals(False)
        if hasattr(self, "path_info_label"):
            self.path_info_label.setText("路径点：未设置")

    def _align_to_path(self):
        if len(self._path_points) < 2:
            return
        volume, spacing, _ = self._mpr_volume()
        if volume is None:
            return
        a, b = self._path_points[-2], self._path_points[-1]
        dz, dy, dx = spacing
        pa = np.array([a[2] * dx, a[1] * dy, a[0] * dz], dtype=np.float64)
        pb = np.array([b[2] * dx, b[1] * dy, b[0] * dz], dtype=np.float64)
        direction = pb - pa
        length = float(np.linalg.norm(direction))
        if length < 1e-6:
            self.status_bar.showMessage("路径两点重合，无法对齐")
            return
        direction /= length
        up = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(up, direction))) > 0.95:
            up = np.array([0.0, 1.0, 0.0])
        u_axis = np.cross(up, direction)
        u_axis /= max(np.linalg.norm(u_axis), 1e-9)
        v_axis = np.cross(direction, u_axis)
        rotation = np.column_stack([u_axis, v_axis, direction])

        ry = np.rad2deg(np.arcsin(np.clip(-rotation[2, 0], -1.0, 1.0)))
        rx = np.rad2deg(np.arctan2(rotation[2, 1], rotation[2, 2]))
        rz = np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0]))
        self.mpr_rotation = rotation
        self._sync_angle_sliders_from_rotation()
        self._apply_rotation_to_main(reset_display=True)

        center = (pa + pb) / 2.0
        z = int(round(center[2] / dz))
        y = int(round(center[1] / dy))
        x = int(round(center[0] / dx))
        self._set_slice_cursor(z, y, x)
        self._recenter_oblique_views()

        self._path_pick_mode = False
        if hasattr(self, "path_pick_button"):
            self.path_pick_button.blockSignals(True)
            self.path_pick_button.setChecked(False)
            self.path_pick_button.blockSignals(False)
        for view in self.oblique_views:
            view.set_pick_enabled(False)
        self.central_tabs.setCurrentIndex(2)
        self.status_bar.showMessage(
            "已按路径对齐：方向 (%.2f, %.2f, %.2f)，中心 (z=%d, y=%d, x=%d)"
            % (direction[0], direction[1], direction[2], z, y, x)
        )

    def _recenter_oblique_views(self, *_):
        """把路径 / 斜切三视图重新居中到当前光标。"""
        if not hasattr(self, "oblique_views"):
            return
        cursor = self._slice_cursor or self._default_slice_cursor()
        if cursor is None:
            return
        for view in self.oblique_views:
            view.recenter(cursor)

    def _update_mpr_controls(self):
        volume, _, _ = self._mpr_volume()
        if not hasattr(self, "mpr_axial_spin") or volume is None:
            return
        nz, ny, nx = volume.shape
        for spin, maximum in ((self.mpr_axial_spin, nz - 1),
                              (self.mpr_coronal_spin, ny - 1),
                              (self.mpr_sagittal_spin, nx - 1)):
            spin.blockSignals(True)
            spin.setRange(0, max(int(maximum), 0))
            spin.blockSignals(False)
        if self._slice_cursor is not None:
            z, y, x = self._slice_cursor
            for spin, value in ((self.mpr_axial_spin, z),
                                (self.mpr_coronal_spin, y),
                                (self.mpr_sagittal_spin, x)):
                spin.blockSignals(True)
                spin.setValue(int(value))
                spin.blockSignals(False)

    # ---------------------------- 底部状态栏 ----------------------------
    def _create_status_bar(self):
        self.status_bar = QStatusBar()
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setMaximumWidth(220)
        self.progress_bar.setRange(0, 100)

        self.status_bar.addPermanentWidget(self.progress_bar)
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪")



    # ---------------------------- 通用辅助 ----------------------------
    def _volume_shape(self):
        try:
            return (int(self.phantom_nz_spin.value()),
                    int(self.phantom_ny_spin.value()),
                    int(self.phantom_nx_spin.value()))
        except (AttributeError, ValueError):
            return (128, 128, 128)

    def _phantom_params(self):
        """收集模体仿真的自定义参数。"""
        return {
            "diameter_x_mm": float(self.phantom_dx_spin.value()),
            "diameter_y_mm": float(self.phantom_dy_spin.value()),
            "height_mm": float(self.phantom_dz_spin.value()),
            "rotation_deg": float(self.phantom_rotation_spin.value()),
            "feature_mm": float(self.phantom_feature_spin.value()),
            "bone_hu": float(self.phantom_bone_spin.value()),
            "soft_hu": float(self.phantom_soft_spin.value()),
        }

    def _output_size(self):
        return (int(self.drr_width_spin.value()),
                int(self.drr_height_spin.value()))

    def _drr_detector_params(self):
        if self.drr_auto_spacing_check.isChecked():
            return (None, None,
                    float(self.drr_offset_x_spin.value()),
                    float(self.drr_offset_y_spin.value()))
        return (float(self.drr_pixel_x_spin.value()),
                float(self.drr_pixel_y_spin.value()),
                float(self.drr_offset_x_spin.value()),
                float(self.drr_offset_y_spin.value()))

    def _detector_rotation(self):
        return (float(self.detector_rx_spin.value()),
                float(self.detector_ry_spin.value()),
                float(self.detector_rz_spin.value()))

    def _update_drr_spacing_enabled(self, auto):
        self.drr_pixel_x_spin.setEnabled(not auto)
        self.drr_pixel_y_spin.setEnabled(not auto)

    def _recon_limit(self):
        try:
            return int(self.recon_limit_spin.value())
        except (AttributeError, ValueError):
            return 128

    @staticmethod
    def _parse_triplet(text, label):
        text = (text or "").strip().lower().replace("，", "x").replace(",", "x")
        text = text.replace("*", "x").replace(" ", "")
        if not text:
            return None
        parts = [part for part in text.split("x") if part]
        if len(parts) != 3:
            raise ValueError("%s 需要 3 个数值（X×Y×Z）" % label)
        return tuple(float(part) for part in parts)

    def _recon_target_grid(self):
        """解析三维输出分辨率/间距，返回内部 (z, y, x) 顺序的参数。"""
        shape_xyz = self._parse_triplet(self.recon_shape_edit.text(), "输出分辨率")
        spacing_xyz = self._parse_triplet(self.recon_spacing_edit.text(), "输出体素间距")
        shape_zyx = None
        spacing_zyx = None
        if shape_xyz is not None:
            shape_zyx = tuple(int(round(v)) for v in shape_xyz[::-1])
            if any(v < 2 for v in shape_zyx):
                raise ValueError("输出分辨率每个方向至少为 2")
        if spacing_xyz is not None:
            if any(v <= 0 for v in spacing_xyz):
                raise ValueError("输出体素间距必须大于 0")
            spacing_zyx = tuple(float(v) for v in spacing_xyz[::-1])
        return shape_zyx, spacing_zyx

    def _prepare_recon_volume(self):
        """按界面设置重采样体数据，返回 (体数据, 间距, 重建体素上限)。"""
        _, volume, spacing = self._postprocess_target()
        if volume is None:
            volume, spacing = self._ensure_ct()
        if self._denoise_applied_to(volume):
            volume = self.denoised_volume
        shape, spacing_out = self._recon_target_grid()
        if shape is None and spacing_out is None:
            return volume, spacing, self._recon_limit()
        resampled, new_spacing = resample_volume(volume, spacing,
                                                 shape, spacing_out)
        # 显式输出网格只决定 MPR 重采样网格；Marching Cubes 的体素上限
        # 始终使用用户在“重建体素上限”中输入的值。
        return resampled, new_spacing, self._recon_limit()

    def _sync_recon_grid_fields(self):
        if self.current_ct is None:
            return
        nz, ny, nx = self.current_ct.shape
        dz, dy, dx = self.ct_spacing
        self.recon_shape_edit.setText("%dx%dx%d" % (nx, ny, nz))
        self.recon_spacing_edit.setText("%.6gx%.6gx%.6g" % (dx, dy, dz))

    def _filter_settings(self):
        """返回 (材料显示名, 厚度 mm, 描述文字)。"""
        display = self.filter_combo.currentText()
        thickness = float(self.filter_thickness_spin.value())
        code = _FILTER_MATERIALS.get(display)
        if code is None:
            description = "固有滤过 2.5 mm Al（无附加滤过）"
        else:
            spec = _FILTER_SPECS.get(code, {})
            description = ("固有滤过 2.5 mm Al + 附加 %s %.2f mm（密度 %.2f g/cm³）"
                           % (spec.get("label", display), thickness,
                              float(spec.get("density", 0.0))))
        return display, thickness, description

    def _update_filter_info(self, *_):
        if not hasattr(self, "filter_info_label"):
            return
        _, _, description = self._filter_settings()
        self.filter_info_label.setText(description)

    def _mean_energy(self):
        display, thickness, _ = self._filter_settings()
        energy, counts = spectrum_curve(
            self.kv_spin.value(), filter_material=display,
            filter_thickness_mm=thickness,
        )
        stats = spectrum_statistics(energy, counts)
        if stats["mean_kev"] <= 0:
            return float(self.kv_spin.value()) * 0.6
        return stats["mean_kev"]

    def _ensure_ct(self):
        if self.current_ct is None:
            shape = self._volume_shape()
            fov_mm = float(self.phantom_size_spin.value())
            self.current_ct, self.ct_spacing = build_demo_volume(
                self.phantom_combo.currentText(), shape, fov_mm,
                params=self._phantom_params()
            )
            self.status_bar.showMessage(
                "未导入数据，已自动生成演示体模：%s" % self.phantom_combo.currentText()
            )
            self._add_layer("原始CT数据")
            self._update_post_target_hint()
        return self.current_ct, self.ct_spacing

    def _error(self, message):
        self.status_bar.showMessage(message, 10000)
        if os.environ.get("XLAB_NO_DIALOG") != "1":
            QMessageBox.warning(self, "提示", message)

    def _show_qimage(self, image):
        if hasattr(self, "central_tabs"):
            self.central_tabs.setCurrentIndex(1)
        pixmap = QPixmap.fromImage(image)
        if hasattr(self, "view_2d"):
            self.view_2d.clear_measurements()
        self.scene_2d.clear()
        self.scene_2d.addPixmap(pixmap)
        width, height = image.width(), image.height()
        self.scene_2d.setSceneRect(0, 0, width, height)
        self.view_2d.fitInView(self.scene_2d.sceneRect(),
                               Qt.AspectRatioMode.KeepAspectRatio)
        if hasattr(self, "view_2d"):
            QTimer.singleShot(0, self.view_2d.fit_scene)

    def _show_2d_image(self, array, overlay=None):
        gray = np.ascontiguousarray(normalize_to_u8(array))
        mask = None
        if overlay is not None:
            candidate = np.asarray(overlay, dtype=bool)
            if candidate.shape == gray.shape:
                mask = candidate

        if mask is not None:
            rgb = np.dstack([gray, gray, gray])
            rgb[mask] = (255, 60, 60)
            rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
            height, width = rgb.shape[:2]
            image = QImage(rgb.data, width, height, 3 * width,
                           QImage.Format.Format_RGB888).copy()
        else:
            height, width = gray.shape
            image = QImage(gray.data, width, height, width,
                           QImage.Format.Format_Grayscale8).copy()
        self._show_qimage(image)

    def _add_layer(self, name):
        if name in self.layer_items:
            self.layer_items[name].setChecked(True)
            return self.layer_items[name]
        item = QListWidgetItem()
        checkbox = QCheckBox(name)
        checkbox.setChecked(True)
        self.layer_list.addItem(item)
        self.layer_list.setItemWidget(item, checkbox)
        self.layer_items[name] = checkbox
        return checkbox



    # ---------------------------- 数据导入 ----------------------------
    def import_data(self):
        """选择导入格式后打开对应的文件对话框。"""
        box = QMessageBox(self)
        box.setWindowTitle("导入数据")
        box.setText("请选择要导入的数据格式")
        dicom_button = box.addButton("DICOM 序列",
                                     QMessageBox.ButtonRole.AcceptRole)
        nifti_button = box.addButton("NIfTI 文件",
                                     QMessageBox.ButtonRole.ActionRole)
        box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is dicom_button:
            self.import_dicom()
        elif clicked is nifti_button:
            self.import_nifti()

    def import_dicom(self, folder=None):
        if isinstance(folder, bool):
            folder = None
        if folder is None:
            folder = QFileDialog.getExistingDirectory(self, "选择DICOM序列文件夹")
        if not folder:
            self.status_bar.showMessage("已取消导入")
            return
        self.status_bar.showMessage("正在加载DICOM: %s" % folder)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            volume, spacing = load_dicom_series(folder)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self._error("DICOM 加载失败：%s" % exc)
            return
        QApplication.restoreOverrideCursor()

        self.current_ct = volume
        self.ct_spacing = spacing
        self.current_drr = None
        self.current_seg2d = None
        self.current_seg3d = None
        self.recon_mesh = None
        self.view_3d.clear_mesh()
        self._reset_denoise_state()
        self._add_layer("原始CT数据")
        self.mpr_recon_volume = None
        self.mpr_recon_spacing = None
        self._sync_recon_grid_fields()
        self._update_post_target_hint()
        self._update_slice_views(reset=True)
        self.status_bar.showMessage(
            "DICOM 加载完成：%s，尺寸 %s，体素 %.2f×%.2f×%.2f mm"
            % (os.path.basename(folder.rstrip("\\/")), volume.shape,
               spacing[0], spacing[1], spacing[2])
        )

    def import_nifti(self, path=None):
        if isinstance(path, bool):
            path = None
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "选择NIfTI文件", "", "NIfTI (*.nii *.nii.gz)"
            )
        if not path:
            self.status_bar.showMessage("已取消导入")
            return
        try:
            volume, spacing = load_nifti_file(path)
        except Exception as exc:
            self._error("NIfTI 加载失败：%s" % exc)
            return

        self.current_ct = volume
        self.ct_spacing = spacing
        self.current_drr = None
        self.current_seg2d = None
        self.current_seg3d = None
        self.recon_mesh = None
        self.view_3d.clear_mesh()
        self._reset_denoise_state()
        self._add_layer("原始CT数据")
        self.mpr_recon_volume = None
        self.mpr_recon_spacing = None
        self._sync_recon_grid_fields()
        self._update_post_target_hint()
        self._update_slice_views(reset=True)
        self.status_bar.showMessage(
            "NIfTI 加载完成：%s，尺寸 %s，体素 %.2f×%.2f×%.2f mm"
            % (os.path.basename(path), volume.shape,
               spacing[0], spacing[1], spacing[2])
        )

    # ---------------------------- DRR ----------------------------
    def run_drr(self):
        try:
            volume, spacing = self._ensure_ct()
        except Exception as exc:
            self._error("无法获取CT数据：%s" % exc)
            return

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(10)
        QApplication.processEvents()
        try:
            width, height = self._output_size()
            pixel_x, pixel_y, offset_x, offset_y = self._drr_detector_params()
            detector = None if pixel_x is None else (pixel_x, pixel_y)
            detector_rx, detector_ry, detector_rz = self._detector_rotation()
            image, pixel_mm = drr_project(
                volume, spacing,
                angle_deg=float(self.angle_spin.value()),
                energy_kev=self._mean_energy(),
                ssd_mm=float(self.ssd_spin.value()),
                sid_mm=float(self.sid_spin.value()),
                out_width=width, out_height=height,
                detector_pixel_mm=detector,
                offset_x_mm=offset_x, offset_y_mm=offset_y,
                detector_rx=detector_rx, detector_ry=detector_ry,
                detector_rz=detector_rz,
            )
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self.progress_bar.setVisible(False)
            self._error("DRR 生成失败：%s" % exc)
            return
        QApplication.restoreOverrideCursor()
        self.progress_bar.setValue(100)
        self.progress_bar.setVisible(False)

        self.current_drr = image
        self.drr_pixel_mm = pixel_mm
        self.view_2d.pixel_spacing_mm = pixel_mm
        self.current_seg2d = None
        self._show_2d_image(image)
        self._add_layer("DRR影像")
        self.carm_view.set_detector_image(image)
        self.status_bar.showMessage(
            "DRR 生成完成：%d×%d px，角度 %.1f°，像素 %.3f×%.3f mm，"
            "探测器偏移 (%.1f, %.1f) mm，姿态 RX %.1f° RY %.1f° RZ %.1f°"
            % (width, height, float(self.angle_spin.value()),
               pixel_mm[0], pixel_mm[1], offset_x, offset_y,
               detector_rx, detector_ry, detector_rz)
        )

    def batch_drr(self, out_dir=None):
        if isinstance(out_dir, bool):
            out_dir = None
        if out_dir is None:
            out_dir = QFileDialog.getExistingDirectory(self, "选择DRR序列输出文件夹")
        if not out_dir:
            self.status_bar.showMessage("已取消批量导出")
            return
        try:
            volume, spacing = self._ensure_ct()
        except Exception as exc:
            self._error("无法获取CT数据：%s" % exc)
            return

        count = int(self.angle_count_spin.value())
        angles = np.linspace(-90.0, 90.0, count)
        width, height = self._output_size()
        pixel_x, pixel_y, offset_x, offset_y = self._drr_detector_params()
        detector = None if pixel_x is None else (pixel_x, pixel_y)
        detector_rx, detector_ry, detector_rz = self._detector_rotation()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.status_bar.showMessage("正在批量生成 %d 张 DRR..." % count)

        self._batch_thread = AlgorithmThread(
            generate_drr_sequence, volume, spacing, out_dir, angles,
            self._mean_energy(), float(self.ssd_spin.value()),
            float(self.sid_spin.value()), width, height,
            detector, offset_x, offset_y,
            detector_rx, detector_ry, detector_rz,
        )
        self._batch_thread.progress.connect(self.progress_bar.setValue)
        self._batch_thread.done.connect(self._on_batch_done)
        self._batch_thread.start()

    def _on_batch_done(self, success, message, paths):
        self.progress_bar.setVisible(False)
        if not success:
            self._error("批量DRR失败：%s" % message)
            return
        if paths:
            self._add_layer("DRR角度序列")
            self.status_bar.showMessage(
                "批量DRR完成：共 %d 张，输出目录 %s"
                % (len(paths), os.path.dirname(paths[0])), 10000
            )
            image = QImage(paths[0])
            if not image.isNull():
                self._show_qimage(image)



    # ---------------------------- 模体仿真 ----------------------------
    def generate_phantom(self):
        try:
            shape = self._volume_shape()
            fov_mm = float(self.phantom_size_spin.value())
            volume, spacing = build_demo_volume(
                self.phantom_combo.currentText(), shape, fov_mm,
                params=self._phantom_params()
            )
        except Exception as exc:
            self._error("模体生成失败：%s" % exc)
            return

        self.current_ct = volume
        self.ct_spacing = spacing
        self.current_drr = None
        self.current_seg2d = None
        self.current_seg3d = None
        self.recon_mesh = None
        self.view_3d.clear_mesh()
        self._reset_denoise_state()
        self.mpr_recon_volume = None
        self.mpr_recon_spacing = None
        self._sync_recon_grid_fields()
        self._update_post_target_hint()
        self._update_slice_views(reset=True)
        self._add_layer("数字模体")
        self.status_bar.showMessage(
            "模体生成完成：%s，尺寸 %s，体素 %.2f×%.2f×%.2f mm"
            % (self.phantom_combo.currentText(), volume.shape,
               spacing[0], spacing[1], spacing[2])
        )

    # ---------------------------- 能谱仿真 ----------------------------
    def generate_spectrum(self):
        display, thickness, description = self._filter_settings()
        filter_text = ("无附加滤过" if display == "无滤过"
                       else "%s %.2f mm" % (display, thickness))
        try:
            energy, counts = spectrum_curve(
                float(self.kv_spin.value()),
                filter_material=display,
                filter_thickness_mm=thickness,
            )
        except Exception as exc:
            self._error("能谱计算失败：%s" % exc)
            return

        self.last_spectrum = (energy, counts)
        stats = spectrum_statistics(energy, counts)
        image = plot_curve_image(
            energy, counts,
            title="%.0f kVp / %s"
                  % (float(self.kv_spin.value()), filter_text),
        )
        self._show_qimage(image)
        self._add_layer("能谱曲线")
        self.status_bar.showMessage(
            "能谱计算完成：平均能量 %.1f keV，能量点 %d 个；%s"
            % (stats["mean_kev"], len(energy), description)
        )

    def run_spectral_drr(self):
        try:
            volume, spacing = self._ensure_ct()
        except Exception as exc:
            self._error("无法获取CT数据：%s" % exc)
            return

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(10)
        QApplication.processEvents()
        try:
            width, height = self._output_size()
            pixel_x, pixel_y, offset_x, offset_y = self._drr_detector_params()
            detector = None if pixel_x is None else (pixel_x, pixel_y)
            display, thickness, _ = self._filter_settings()
            detector_rx, detector_ry, detector_rz = self._detector_rotation()
            image, pixel_mm = spectral_drr(
                volume, spacing,
                float(self.angle_spin.value()),
                float(self.kv_spin.value()),
                display,
                float(self.ssd_spin.value()),
                float(self.sid_spin.value()),
                width, height,
                detector_pixel_mm=detector,
                offset_x_mm=offset_x, offset_y_mm=offset_y,
                filter_material=display,
                filter_thickness_mm=thickness,
                detector_rx=detector_rx, detector_ry=detector_ry,
                detector_rz=detector_rz,
            )
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self.progress_bar.setVisible(False)
            self._error("能谱DRR生成失败：%s" % exc)
            return
        QApplication.restoreOverrideCursor()
        self.progress_bar.setValue(100)
        self.progress_bar.setVisible(False)

        self.current_drr = image
        self.drr_pixel_mm = pixel_mm
        self.view_2d.pixel_spacing_mm = pixel_mm
        self.current_seg2d = None
        self._show_2d_image(image)
        self._add_layer("能谱DRR影像")
        self.carm_view.set_detector_image(image)
        self.status_bar.showMessage(
            "能谱DRR完成：%d×%d px，%.0f kVp / %s，像素 %.3f×%.3f mm，"
            "探测器姿态 RX %.1f° RY %.1f° RZ %.1f°"
            % (width, height, float(self.kv_spin.value()),
               "无附加滤过" if display == "无滤过"
               else "%s %.2f mm" % (display, thickness),
               pixel_mm[0], pixel_mm[1],
               detector_rx, detector_ry, detector_rz)
        )



    # ---------------------------- 骨骼分割 ----------------------------
    def run_bone_seg2d(self):
        """二维骨骼分割（DRR成像页）。"""
        method = self.seg2d_method_combo.currentText()
        note = ""

        if self.current_drr is None:
            self.run_drr()
            if self.current_drr is None:
                return
        drr = self.current_drr

        try:
            if method == "区域生长":
                mask = region_grow_mask(drr)  # 默认从最亮像素（骨）开始生长
                threshold = float(np.min(drr[mask])) if mask.any() else 0.0
                note = "（种子点取最亮像素，即骨）"
            else:
                if method in ("深度学习模型", "手动勾画"):
                    note = "（当前未配置模型/交互画笔，已回退到 Otsu 阈值分割）"
                # 先区分空气与人体，再在人体范围内区分软组织与骨
                body_threshold = otsu_threshold(drr)
                body = drr > body_threshold
                if int(body.sum()) < 16:
                    body = np.ones_like(drr, dtype=bool)
                threshold = otsu_threshold(drr, sample_mask=body)
                mask = body & (drr >= threshold)
        except Exception as exc:
            self._error("分割失败：%s" % exc)
            return

        self.current_seg2d = mask
        self._show_2d_image(drr, overlay=mask)
        self._add_layer("二维骨骼分割")
        self.status_bar.showMessage(
            "二维分割完成（%s）：阈值 %.3f，骨像素占比 %.2f%%%s"
            % (method, threshold, float(mask.mean() * 100.0), note)
        )

    def run_bone_seg3d(self, *_):
        """三维骨骼分割（三维后处理页，可作用于导入数据或重建后数据）。"""
        method = self.seg3d_method_combo.currentText()
        note = ""
        source, volume, spacing = self._postprocess_target()
        if volume is None:
            if source == "recon":
                self._error("还没有重建后数据，请先在“三维重建”中执行重建")
                return
            try:
                volume, spacing = self._ensure_ct()
            except Exception as exc:
                self._error("无法获取CT数据：%s" % exc)
                return
            _, volume, spacing = self._postprocess_target()

        threshold = float(self.thresh3d_min.value())
        try:
            if method == "区域生长":
                mask = region_grow_mask(volume)
                note = "（种子点取最亮体素）"
            else:
                if method == "深度学习模型":
                    note = "（算法接口预留，当前回退到 HU 阈值分割）"
                elif method == "手动勾画":
                    note = "（交互勾画暂未配置，当前回退到 HU 阈值分割）"
                mask = volume >= threshold
            mask = np.asarray(mask, dtype=bool)
        except Exception as exc:
            self._error("分割失败：%s" % exc)
            return

        self.current_seg3d = mask
        self._update_slice_views()
        voxel_mm3 = float(np.prod(spacing))
        ratio = float(mask.mean() * 100.0)
        self._add_layer("三维骨骼分割")
        self.status_bar.showMessage(
            "三维分割完成（%s，%s）：阈值 %.0f HU，骨体积 %.1f cm³，"
            "占比 %.2f%%%s"
            % (method, "重建后数据" if source == "recon" else "原始数据",
               threshold, mask.sum() * voxel_mm3 / 1000.0, ratio, note)
        )

    def refine_segment2d(self):
        if self.current_seg2d is None:
            self._error("没有可后处理的二维分割结果，请先执行二维分割")
            return
        try:
            refined = refine_mask(self.current_seg2d, min_size=24)
        except Exception as exc:
            self._error("后处理失败：%s" % exc)
            return
        self.current_seg2d = refined
        self._show_2d_image(self.current_drr, overlay=refined)
        self.status_bar.showMessage(
            "二维分割后处理完成：骨像素占比 %.2f%%"
            % float(refined.mean() * 100.0)
        )

    def refine_segment3d(self):
        if self.current_seg3d is None:
            self._error("没有可后处理的三维分割结果，请先执行三维分割")
            return
        try:
            refined = refine_mask(self.current_seg3d, min_size=64,
                                  fill_holes=False)
        except Exception as exc:
            self._error("后处理失败：%s" % exc)
            return
        self.current_seg3d = refined
        self._update_slice_views()
        _, _, spacing = self._postprocess_target()
        spacing = spacing if spacing is not None else self.ct_spacing
        self.status_bar.showMessage(
            "三维分割后处理完成：剩余骨体积 %.1f cm³"
            % (float(refined.sum()) * float(np.prod(spacing)) / 1000.0)
        )

    # ---------------------------- 三维后处理 ----------------------------
    def _create_param_widget(self, param, value=None):
        """按参数元数据创建数值 / 整数 / 布尔控件（降噪、校准共用）。"""
        kind = param.get("kind", "float")
        initial = param["default"] if value is None else value
        if kind == "bool":
            widget = QCheckBox()
            widget.setChecked(bool(initial))
        elif kind == "int":
            widget = self._int_spin(param["min"], param["max"], initial,
                                    param.get("suffix", ""),
                                    max(1, int(param.get("step", 1))))
        else:
            widget = self._spin(param["min"], param["max"], initial,
                                param.get("suffix", ""),
                                float(param.get("step", 0.1)),
                                int(param.get("decimals", 2)))
        if param.get("tooltip"):
            widget.setToolTip(param["tooltip"])
        return widget

    @staticmethod
    def _collect_widget_values(widgets):
        """读取动态参数控件当前值。"""
        values = {}
        for name, widget in widgets.items():
            if isinstance(widget, QCheckBox):
                values[name] = bool(widget.isChecked())
            elif isinstance(widget, QDoubleSpinBox):
                values[name] = float(widget.value())
            elif isinstance(widget, QSpinBox):
                values[name] = int(widget.value())
        return values

    def _rebuild_denoise_param_widgets(self, *_):
        """按当前算法的参数表动态生成参数控件。"""
        if not hasattr(self, "denoise_param_layout"):
            return
        layout = self.denoise_param_layout
        while layout.rowCount():
            layout.removeRow(0)
        self.prior_status_label = None
        self.dictionary_generator_combo = None
        self.dictionary_nmax_spin = None
        self.dictionary_do3d_check = None
        self.denoise_param_widgets = {}
        method = self.denoise_combo.currentText()
        spec = DENOISE_ALGORITHMS.get(method)
        if spec is None:
            return
        if "dictionary" in spec.get("extra_data", []):
            self._build_dictionary_controls(layout, spec)
        for param in spec["parameters"]:
            widget = self._create_param_widget(param)
            layout.addRow(param["label"] + ":", widget)
            self.denoise_param_widgets[param["name"]] = widget

        for key in spec.get("extra_data", []):
            if key == "prior":
                self.prior_status_label = QLabel(self._prior_status_text())
                self.prior_status_label.setWordWrap(True)
                load_button = QPushButton("加载…")
                load_button.clicked.connect(self._load_prior_volume)
                clear_button = QPushButton("清除")
                clear_button.clicked.connect(self._clear_prior_volume)
                row = QWidget()
                row_layout = QHBoxLayout(row)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.addWidget(load_button)
                row_layout.addWidget(clear_button)
                row_layout.addWidget(self.prior_status_label, 1)
                layout.addRow("先验数据:", row)

    def _build_dictionary_controls(self, layout, spec):
        generators = list(spec.get("dictionary_generators")
                          or DICTIONARY_GENERATORS)
        combo = QComboBox()
        combo.addItem("请选择")
        combo.addItems(generators)
        if self.dictionary_generator_name in generators:
            combo.setCurrentText(self.dictionary_generator_name)
        combo.currentTextChanged.connect(self._on_dictionary_generator_changed)
        self.dictionary_generator_combo = combo
        layout.addRow("字典生成:", combo)

        for param in (spec.get("dictionary_parameters")
                      or DICTIONARY_PARAMETERS):
            if param.get("kind") == "bool":
                widget = self._create_param_widget(
                    param, self.dictionary_do3d_value)
                widget.toggled.connect(self._on_dictionary_do3d_toggled)
                self.dictionary_do3d_check = widget
            else:
                widget = self._create_param_widget(
                    param, self.dictionary_nmax_value)
                widget.valueChanged.connect(self._on_dictionary_nmax_changed)
                self.dictionary_nmax_spin = widget
            layout.addRow(param["label"] + ":", widget)

    def _on_dictionary_generator_changed(self, text):
        self.dictionary_generator_name = (
            text if text in DICTIONARY_GENERATORS else "")
        self._invalidate_dictionary_cache()

    def _on_dictionary_nmax_changed(self, value):
        self.dictionary_nmax_value = int(value)
        self._invalidate_dictionary_cache()

    def _on_dictionary_do3d_toggled(self, checked):
        self.dictionary_do3d_value = bool(checked)
        self._invalidate_dictionary_cache()

    def _invalidate_dictionary_cache(self):
        self.denoise_dictionary = None
        self._dictionary_cache_key = None

    def _prior_status_text(self):
        if self.prior_volume is None:
            return "未加载（默认使用待处理数据本身）"
        return "%s %s" % (self._prior_name or "已加载",
                          tuple(int(v) for v in self.prior_volume.shape))

    def _collect_denoise_params(self):
        return self._collect_widget_values(self.denoise_param_widgets)

    def _load_prior_volume(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择先验体数据", "",
            "体数据 (*.npy *.nii *.nii.gz);;所有文件 (*)")
        if not path:
            return
        try:
            lower = path.lower()
            if lower.endswith(".npy"):
                data = np.load(path)
            elif lower.endswith(".nii") or lower.endswith(".nii.gz"):
                data, _ = load_nifti_file(path)
            else:
                raise ValueError("仅支持 .npy / .nii / .nii.gz")
            data = np.asarray(data, dtype=np.float32)
            if data.ndim != 3:
                raise ValueError("先验数据必须是三维数组")
        except Exception as exc:
            self._error("先验数据加载失败：%s" % exc)
            return
        self.prior_volume = data
        self._prior_name = os.path.basename(path)
        label = getattr(self, "prior_status_label", None)
        if label is not None:
            label.setText(self._prior_status_text())
        self.status_bar.showMessage(
            "先验数据已加载：%s %s" % (self._prior_name, data.shape))

    def _clear_prior_volume(self):
        self.prior_volume = None
        self._prior_name = ""
        label = getattr(self, "prior_status_label", None)
        if label is not None:
            label.setText(self._prior_status_text())

    def _on_denoise_toggled(self, checked):
        self.denoise_enabled = bool(checked)
        if checked and self.denoised_volume is None:
            self.status_bar.showMessage(
                "降噪已开启，但还没有降噪结果：请点击“执行降噪”")
        self._update_denoise_status()
        self._refresh_denoise_display()

    def _update_denoise_status(self):
        if not hasattr(self, "denoise_status_label"):
            return
        if self.denoised_volume is None:
            self.denoise_status_label.setText("当前：未执行降噪")
            return
        _, volume, _ = self._postprocess_target()
        if self._denoise_applied_to(volume):
            self.denoise_status_label.setText(
                "当前：已启用降噪（%s），三视图 / 三维显示降噪结果"
                % self.denoise_method)
        elif self.denoise_enabled:
            self.denoise_status_label.setText(
                "当前：降噪结果与所选数据不匹配（数据可能已更新），"
                "请重新执行降噪")
        else:
            self.denoise_status_label.setText(
                "当前：已有降噪结果（%s），开关关闭时显示原数据"
                % self.denoise_method)

    def _reset_denoise_state(self):
        self.denoised_volume = None
        self.denoised_spacing = None
        self.denoise_source_volume = None
        self.denoise_method = ""
        self.denoise_enabled = False
        if hasattr(self, "denoise_enable_check"):
            self.denoise_enable_check.blockSignals(True)
            self.denoise_enable_check.setChecked(False)
            self.denoise_enable_check.blockSignals(False)
        self._update_denoise_status()

    def _refresh_denoise_display(self):
        if self.current_ct is None:
            return
        self._update_slice_views()
        volume, spacing = self._active_volume()
        if (hasattr(self, "view_3d") and self.view_3d.volume is not None
                and volume is not None):
            azimuth = self.view_3d.azimuth
            elevation = self.view_3d.elevation
            zoom = self.view_3d.zoom
            self.view_3d.set_volume(
                volume, spacing,
                float(self.mpr_level_spin.value()),
                max(float(self.mpr_window_spin.value()), 1.0),
            )
            self.view_3d.azimuth = azimuth
            self.view_3d.elevation = elevation
            self.view_3d.zoom = zoom
            self.view_3d.render()

    def run_denoise(self):
        method = self.denoise_combo.currentText()
        if method not in DENOISE_ALGORITHMS:
            self._error("未知降噪算法：%s" % method)
            return
        source, volume, spacing = self._postprocess_target()
        if volume is None:
            if source == "recon":
                self._error("还没有重建后数据，请先在“三维重建”中执行重建")
                return
            try:
                volume, spacing = self._ensure_ct()
            except Exception as exc:
                self._error("无法获取CT数据：%s" % exc)
                return
            source, volume, spacing = self._postprocess_target()

        params = self._collect_denoise_params()
        extra = {}
        spec = DENOISE_ALGORITHMS[method]
        if "prior" in spec.get("extra_data", []):
            prior = self.prior_volume
            if prior is not None and tuple(prior.shape) != tuple(volume.shape):
                try:
                    prior, _ = resample_volume(
                        prior, (1.0, 1.0, 1.0),
                        target_shape=tuple(volume.shape))
                except Exception as exc:
                    self._error("先验数据重采样失败：%s" % exc)
                    return
            extra["prior"] = prior
        if "dictionary" in spec.get("extra_data", []):
            generator = self.dictionary_generator_name
            if generator not in DICTIONARY_GENERATORS:
                self._error(
                    "请先选择一种字典：generateLegendreDictionary 或 "
                    "generateDCTDictionary")
                return
            cache_key = (generator, int(self.dictionary_nmax_value),
                         bool(self.dictionary_do3d_value))
            if (self.denoise_dictionary is None
                    or self._dictionary_cache_key != cache_key):
                try:
                    self.denoise_dictionary = generate_dictionary(
                        generator, N_max=self.dictionary_nmax_value,
                        do3D=self.dictionary_do3d_value)
                except Exception as exc:
                    self._error("字典生成失败：%s" % exc)
                    return
                self._dictionary_cache_key = cache_key
            extra["dictionary"] = self.denoise_dictionary

        started = time.perf_counter()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(True)
        self.status_bar.showMessage("正在执行 %s 三维降噪…" % method)
        QApplication.processEvents()
        try:
            result = denoise_volume(volume, method, params, extra_data=extra)
        except Exception as exc:
            self._error("降噪失败：%s" % exc)
            return
        finally:
            QApplication.restoreOverrideCursor()
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setVisible(False)

        self.denoised_volume = np.asarray(result, dtype=np.float32)
        self.denoised_spacing = spacing
        self.denoise_source_volume = volume
        self.denoise_source_key = source
        self.denoise_method = method
        self.denoise_enabled = True
        self.denoise_enable_check.blockSignals(True)
        self.denoise_enable_check.setChecked(True)
        self.denoise_enable_check.blockSignals(False)
        self._refresh_denoise_display()
        self._update_denoise_status()
        self._add_layer("降噪结果")
        self.status_bar.showMessage(
            "降噪完成：%s（%s），耗时 %.1f s；三视图 / 三维显示降噪结果"
            % (method, "重建后数据" if source == "recon" else "原始数据",
               time.perf_counter() - started), 12000)

    def clear_denoise(self):
        self._reset_denoise_state()
        self._refresh_denoise_display()
        self.status_bar.showMessage("已清除降噪结果，三视图 / 三维显示原数据")

    def run_screw_detection(self):
        method_text = self.screw_method_combo.currentText()
        source, volume, spacing = self._postprocess_target()
        if volume is None:
            if source == "recon":
                self._error("还没有重建后数据，请先在“三维重建”中执行重建")
                return
            try:
                volume, spacing = self._ensure_ct()
            except Exception as exc:
                self._error("无法获取CT数据：%s" % exc)
                return
        config = ScrewDetectionConfig(
            method=SCREW_METHOD_KEYS.get(method_text, "traditional"),
            threshold_hu=float(self.screw_threshold_spin.value()),
            min_length_mm=float(self.screw_min_length_spin.value()),
        )
        try:
            result = detect_screws(volume, spacing, config)
        except NotImplementedError as exc:
            self.status_bar.showMessage(str(exc), 12000)
            if os.environ.get("XLAB_NO_DIALOG") != "1":
                QMessageBox.information(self, "螺钉识别", str(exc))
            return
        except Exception as exc:
            self._error("螺钉识别失败：%s" % exc)
            return
        self.screw_result = result
        self._add_layer("螺钉识别")
        count = (result.count() if isinstance(result, ScrewDetectionResult)
                 else 0)
        message = getattr(result, "message", "")
        self.status_bar.showMessage(
            "螺钉识别完成（%s）：共 %d 颗%s"
            % (method_text, count, ("，" + message) if message else ""), 12000)

    # ---------------------------- 校准参数 ----------------------------
    def _rebuild_calibration_params(self, *_):
        """按当前校准项的参数表动态生成控件。"""
        if not hasattr(self, "calibration_param_layout"):
            return
        layout = self.calibration_param_layout
        while layout.rowCount():
            layout.removeRow(0)
        self.calibration_param_widgets = {}
        item = get_calibration_item(self.calibration_combo.currentData())
        if item is None:
            return
        for param in item["parameters"]:
            widget = self._create_param_widget(param)
            layout.addRow(param["label"] + ":", widget)
            self.calibration_param_widgets[param["name"]] = widget

    def _collect_calibration_params(self):
        return self._collect_widget_values(self.calibration_param_widgets)

    def run_calibration(self):
        key = self.calibration_combo.currentData()
        item = get_calibration_item(key)
        if item is None:
            self._error("未知校准项：%s" % key)
            return
        source, volume, spacing = self._postprocess_target()
        if volume is None:
            if source == "recon":
                self._error("还没有重建后数据，请先在“三维重建”中执行重建")
                return
            try:
                volume, spacing = self._ensure_ct()
            except Exception as exc:
                self._error("无法获取CT数据：%s" % exc)
                return
            source, volume, spacing = self._postprocess_target()
        params = self._collect_calibration_params()
        try:
            result = execute_calibration(key, volume, spacing, params)
        except NotImplementedError as exc:
            self.status_bar.showMessage(str(exc), 12000)
            if os.environ.get("XLAB_NO_DIALOG") != "1":
                QMessageBox.information(self, "校准", str(exc))
            return
        except Exception as exc:
            self._error("校准失败：%s" % exc)
            return
        message = ""
        if isinstance(result, dict):
            message = str(result.get("message", ""))
        self.status_bar.showMessage(
            "校准完成：%s%s"
            % (item["label"], ("，" + message) if message else ""), 12000)

    # ---------------------------- 三维重建 ----------------------------
    def _fdk_config(self):
        """从界面收集 FDK 参数；当前只保存，不执行算法。"""
        shape, spacing = self._recon_target_grid()
        scan_mode = self.fdk_scan_combo.currentText()
        mar_enabled = bool(self.fdk_mar_check.isChecked())
        return FDKConfig(
            filter_kernel=self.fdk_kernel_combo.currentText(),
            scan_mode=scan_mode,
            short_scan=scan_mode.startswith("短"),
            mar_enabled=mar_enabled,
            mar_method=(FDK_MAR_METHODS[1] if mar_enabled
                        else FDK_MAR_METHODS[0]),
            postprocess="关闭",
            postprocess_strength=0.0,
            window_center=float(self.mpr_level_spin.value()),
            window_width=max(float(self.mpr_window_spin.value()), 1.0),
            output_shape=shape,
            output_spacing=spacing,
            extra={"voxel_limit": int(self.recon_limit_spin.value())},
        )

    def run_fdk_reconstruct(self):
        """FDK 锥形束重建入口。"""
        try:
            config = self._fdk_config()
        except Exception as exc:
            self._error("FDK 参数错误：%s" % exc)
            return
        try:
            result = fdk_reconstruct(None, None, config)
        except NotImplementedError as exc:
            self.status_bar.showMessage("FDK 重建暂不可用：%s" % exc, 12000)
            self._add_layer("FDK重建")
            return
        except Exception as exc:
            self._error("FDK 重建失败：%s" % exc)
            return
        self.status_bar.showMessage(
            "FDK 重建接口返回：%s；滤波核 %s，%s，MAR=%s，后处理=%s"
            % (type(result).__name__, config.filter_kernel,
               config.scan_mode, "开" if config.mar_enabled else "关",
               config.postprocess), 12000)

    def run_3d_recon(self):
        try:
            volume, spacing, recon_limit = self._prepare_recon_volume()
        except Exception as exc:
            self._error("三维输出参数错误：%s" % exc)
            return

        iso = float(self.recon_thresh.value())
        self.mpr_recon_volume = volume
        self.mpr_recon_spacing = spacing
        self._update_post_target_hint()
        self._update_denoise_status()
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(20)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            method = self.recon_method.currentText()
            if "Volume" in method:
                self.recon_mesh = None
                self.view_3d.set_volume(
                    volume, spacing,
                    float(self.mpr_level_spin.value()),
                    max(float(self.mpr_window_spin.value()), 1.0),
                )
                self.progress_bar.setValue(100)
                self.progress_bar.setVisible(False)
                QApplication.restoreOverrideCursor()
                self.central_tabs.setCurrentIndex(0)
                if self._using_recon_data():
                    self._update_slice_views(reset=True)
                self._add_layer("三维体渲染")
                self.status_bar.showMessage(
                    "三维体渲染完成：包含软组织与骨组织；"
                    "窗口选择 %s，窗宽 %d HU，窗位 %d HU"
                    % (self.window_preset_combo.currentText(),
                       self.mpr_window_spin.value(),
                       self.mpr_level_spin.value())
                )
                return
            if "MIP" in method:
                self._show_mip(volume)
                self.progress_bar.setValue(100)
                self.progress_bar.setVisible(False)
                QApplication.restoreOverrideCursor()
                self._add_layer("三维MIP影像")
                self.status_bar.showMessage("体绘制 MIP 完成：沿前后方向取最大密度投影")
                return

            verts, faces, normals = marching_cubes_mesh(
                volume, spacing, iso,
                max_dim=recon_limit,
                smooth=bool(self.smooth_check.isChecked()),
                solidify=bool(self.recon_solid_check.isChecked()),
            )
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            self.progress_bar.setVisible(False)
            self._error("三维重建失败：%s" % exc)
            return
        QApplication.restoreOverrideCursor()

        self.progress_bar.setValue(80)
        self.progress_bar.setVisible(False)
        self.recon_mesh = (verts, faces, normals)
        self.view_3d.set_mesh(verts, faces, normals)
        self.central_tabs.setCurrentIndex(0)
        if self._using_recon_data():
            self._update_slice_views(reset=True)
        self._add_layer("三维重建模型")
        self.status_bar.showMessage(
            "三维重建完成：%d 个三角面，等值面 %.0f HU，"
            "网格 %d×%d×%d，体素 %.2f×%.2f×%.2f mm"
            "（鼠标左键拖动旋转，滚轮缩放）"
            % (len(faces), iso,
               volume.shape[2], volume.shape[1], volume.shape[0],
               spacing[2], spacing[1], spacing[0])
        )

    def _show_mip(self, volume):
        projection = np.asarray(volume, dtype=np.float32).max(axis=1)
        self._show_2d_image(projection[::-1])



    # ---------------------------- 导出 ----------------------------
    def export_result(self, path=None):
        if isinstance(path, bool):
            path = None
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self, "导出结果", "",
                "PNG图像 (*.png);;STL模型 (*.stl);;NIfTI (*.nii);;DICOM (*.dcm)"
            )
        if not path:
            self.status_bar.showMessage("已取消导出")
            return

        suffix = os.path.splitext(path)[1].lower()
        try:
            if suffix == ".png":
                if self.current_seg2d is not None and self.current_drr is not None:
                    gray = normalize_to_u8(self.current_drr)
                    rgb = np.dstack([gray, gray, gray])
                    rgb[self.current_seg2d] = (255, 60, 60)
                    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
                    height, width = rgb.shape[:2]
                    image = QImage(rgb.data, width, height, 3 * width,
                                   QImage.Format.Format_RGB888).copy()
                    ok = image.save(path)
                elif self.current_drr is not None:
                    ok = save_array_png(path, self.current_drr)
                elif self.current_ct is not None:
                    ok = save_array_png(path, self.current_ct[self.current_ct.shape[0] // 2])
                else:
                    raise RuntimeError("当前没有可导出的图像")
                if not ok:
                    raise RuntimeError("PNG 写入失败")
            elif suffix == ".stl":
                if self.recon_mesh is None:
                    volume, spacing, limit = self._prepare_recon_volume()
                    verts, faces, normals = marching_cubes_mesh(
                        volume, spacing, float(self.recon_thresh.value()),
                        max_dim=limit,
                        smooth=bool(self.smooth_check.isChecked()),
                        solidify=bool(self.recon_solid_check.isChecked()),
                    )
                    self.recon_mesh = (verts, faces, normals)
                write_binary_stl(path, self.recon_mesh[0], self.recon_mesh[1])
            elif suffix == ".nii":
                volume, spacing = self._ensure_ct()
                save_nifti_file(path, volume, spacing)
            elif suffix == ".dcm":
                if self.current_drr is not None:
                    save_dicom_image(path, self.current_drr)
                else:
                    volume, _ = self._ensure_ct()
                    save_dicom_image(path, volume[volume.shape[0] // 2])
            else:
                raise RuntimeError("不支持的导出格式：%s" % suffix)
        except Exception as exc:
            self._error("导出失败：%s" % exc)
            return
        self.status_bar.showMessage("已导出至：%s" % path, 10000)

    def batch_export_drr(self):
        self.batch_drr()

    # ---------------------------- 视图与工具 ----------------------------
    def reset_2d_view(self):
        self.central_tabs.setCurrentIndex(1)
        self.view_2d.fitInView(self.scene_2d.sceneRect(),
                               Qt.AspectRatioMode.KeepAspectRatio)

    def reset_3d_view(self):
        self.central_tabs.setCurrentIndex(0)
        if self.view_3d.mesh is not None or self.view_3d.volume is not None:
            self.view_3d.azimuth = 30.0
            self.view_3d.elevation = 15.0
            self.view_3d.zoom = 1.0
            self.view_3d.render()
        self.view_3d.fitInView(self.view_3d.scene().sceneRect(),
                               Qt.AspectRatioMode.KeepAspectRatio)

    def set_four_view(self):
        self.left_dock.setVisible(True)
        self.right_dock.setVisible(True)
        self.central_tabs.setCurrentIndex(0)
        for view in self.slice_views + (self.view_3d,):
            view.setVisible(True)
        self.viewer_splitter.setSizes([400, 400])
        self._viewer_top_splitter.setSizes([400, 400])
        self._viewer_bottom_splitter.setSizes([400, 400])
        self.status_bar.showMessage(
            "已切换为四视图布局（横断面 / 冠状面 / 矢状面 / 三维），"
            "拖动分隔条可调整每个视图大小"
        )

    def set_single_view(self):
        self.left_dock.setVisible(False)
        self.right_dock.setVisible(False)
        self.central_tabs.setCurrentIndex(0)
        for view in self.slice_views:
            view.setVisible(False)
        self.view_3d.setVisible(True)
        self.status_bar.showMessage(
            "已只显示三维视图，可通过“四视图布局”恢复三视图"
        )

    def enable_measure(self):
        self.measure_enabled = not self.measure_enabled
        self.view_2d.set_measure_enabled(self.measure_enabled)
        if self.measure_enabled:
            spacing_x, spacing_y = self.view_2d.spacing_xy()
            self.status_bar.showMessage(
                "测量模式已开启：点击两点测量（像素 %.3f×%.3f mm）"
                % (spacing_x, spacing_y)
            )
        else:
            self.view_2d.clear_measurements()
            self.status_bar.showMessage("测量模式已关闭")

    def open_knowledge_records(self):
        """打开“知识学习记录”窗口；重复点击时复用已创建的窗口并刷新文档。"""
        dialog = self._knowledge_dialog
        if dialog is not None:
            try:
                dialog.reload()
                dialog.show()
                dialog.raise_()
                dialog.activateWindow()
                return
            except RuntimeError:
                self._knowledge_dialog = None
        dialog = KnowledgeDialog(self)
        self._knowledge_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _collect_params(self):
        return {
            "ssd": self.ssd_spin.value(),
            "sid": self.sid_spin.value(),
            "angle": self.angle_spin.value(),
            "drr_detector_rx": self.detector_rx_spin.value(),
            "drr_detector_ry": self.detector_ry_spin.value(),
            "drr_detector_rz": self.detector_rz_spin.value(),
            "drr_width": self.drr_width_spin.value(),
            "drr_height": self.drr_height_spin.value(),
            "drr_pixel_x": self.drr_pixel_x_spin.value(),
            "drr_pixel_y": self.drr_pixel_y_spin.value(),
            "drr_offset_x": self.drr_offset_x_spin.value(),
            "drr_offset_y": self.drr_offset_y_spin.value(),
            "drr_auto_spacing": self.drr_auto_spacing_check.isChecked(),
            "angle_count": self.angle_count_spin.value(),
            "phantom": self.phantom_combo.currentText(),
            "phantom_size": self.phantom_size_spin.value(),
            "phantom_dx": self.phantom_dx_spin.value(),
            "phantom_dy": self.phantom_dy_spin.value(),
            "phantom_dz": self.phantom_dz_spin.value(),
            "phantom_rotation": self.phantom_rotation_spin.value(),
            "phantom_feature": self.phantom_feature_spin.value(),
            "phantom_bone_hu": self.phantom_bone_spin.value(),
            "phantom_soft_hu": self.phantom_soft_spin.value(),
            "phantom_nx": self.phantom_nx_spin.value(),
            "phantom_ny": self.phantom_ny_spin.value(),
            "phantom_nz": self.phantom_nz_spin.value(),
            "kvp": self.kv_spin.value(),
            "filtration": self.filter_combo.currentText(),
            "filter_thickness": self.filter_thickness_spin.value(),
            "seg2d_method": self.seg2d_method_combo.currentText(),
            "seg3d_method": self.seg3d_method_combo.currentText(),
            "seg3d_threshold": self.thresh3d_min.value(),
            "post_target": self.post_target_combo.currentText(),
            "denoise_method": self.denoise_combo.currentText(),
            "dictionary_generator": self.dictionary_generator_name,
            "dictionary_nmax": self.dictionary_nmax_value,
            "dictionary_do3d": self.dictionary_do3d_value,
            "screw_method": self.screw_method_combo.currentText(),
            "screw_threshold": self.screw_threshold_spin.value(),
            "screw_min_length": self.screw_min_length_spin.value(),
            "calibration_item": self.calibration_combo.currentData(),
            "recon_method": self.recon_method.currentText(),
            "recon_threshold": self.recon_thresh.value(),
            "recon_limit": self.recon_limit_spin.value(),
            "recon_shape": self.recon_shape_edit.text(),
            "recon_spacing": self.recon_spacing_edit.text(),
            "recon_solid": self.recon_solid_check.isChecked(),
            "fdk_kernel": self.fdk_kernel_combo.currentText(),
            "fdk_scan": self.fdk_scan_combo.currentText(),
            "fdk_mar": self.fdk_mar_check.isChecked(),
            "mpr_window": self.mpr_window_spin.value(),
            "mpr_level": self.mpr_level_spin.value(),
            "oblique_rx": self.oblique_rx_slider.value(),
            "oblique_ry": self.oblique_ry_slider.value(),
            "oblique_rz": self.oblique_rz_slider.value(),
            "oblique_offset": self.oblique_offset_slider.value(),
            "smooth": self.smooth_check.isChecked(),
        }



    def _apply_params(self, params):
        dictionary_keys = ("dictionary_generator", "dictionary_nmax",
                           "dictionary_do3d")
        if "dictionary_generator" in params:
            name = str(params["dictionary_generator"])
            self.dictionary_generator_name = (
                name if name in DICTIONARY_GENERATORS else "")
        if "dictionary_nmax" in params:
            nmax = int(params["dictionary_nmax"])
            self.dictionary_nmax_value = max(2, min(16, nmax))
        if "dictionary_do3d" in params:
            self.dictionary_do3d_value = bool(params["dictionary_do3d"])
        if any(key in params for key in dictionary_keys):
            self._invalidate_dictionary_cache()
        pairs = (
            (self.ssd_spin, "ssd", float),
            (self.sid_spin, "sid", float),
            (self.angle_spin, "angle", float),
            (self.detector_rx_spin, "drr_detector_rx", float),
            (self.detector_ry_spin, "drr_detector_ry", float),
            (self.detector_rz_spin, "drr_detector_rz", float),
            (self.drr_width_spin, "drr_width", int),
            (self.drr_height_spin, "drr_height", int),
            (self.drr_pixel_x_spin, "drr_pixel_x", float),
            (self.drr_pixel_y_spin, "drr_pixel_y", float),
            (self.drr_offset_x_spin, "drr_offset_x", float),
            (self.drr_offset_y_spin, "drr_offset_y", float),
            (self.angle_count_spin, "angle_count", int),
            (self.phantom_size_spin, "phantom_size", float),
            (self.phantom_dx_spin, "phantom_dx", float),
            (self.phantom_dy_spin, "phantom_dy", float),
            (self.phantom_dz_spin, "phantom_dz", float),
            (self.phantom_rotation_spin, "phantom_rotation", float),
            (self.phantom_feature_spin, "phantom_feature", float),
            (self.phantom_bone_spin, "phantom_bone_hu", float),
            (self.phantom_soft_spin, "phantom_soft_hu", float),
            (self.phantom_nx_spin, "phantom_nx", int),
            (self.phantom_ny_spin, "phantom_ny", int),
            (self.phantom_nz_spin, "phantom_nz", int),
            (self.kv_spin, "kvp", float),
            (self.filter_thickness_spin, "filter_thickness", float),
            (self.thresh3d_min, "seg3d_threshold", float),
            (self.screw_threshold_spin, "screw_threshold", float),
            (self.screw_min_length_spin, "screw_min_length", float),
            (self.recon_thresh, "recon_threshold", float),
            (self.recon_limit_spin, "recon_limit", int),
            (self.mpr_window_spin, "mpr_window", int),
            (self.mpr_level_spin, "mpr_level", int),
            (self.oblique_rx_slider, "oblique_rx", int),
            (self.oblique_ry_slider, "oblique_ry", int),
            (self.oblique_rz_slider, "oblique_rz", int),
            (self.oblique_offset_slider, "oblique_offset", int),
        )
        for widget, key, caster in pairs:
            if key in params:
                widget.setValue(caster(params[key]))
        combos = (
            (self.phantom_combo, "phantom"),
            (self.filter_combo, "filtration"),
            (self.seg2d_method_combo, "seg2d_method"),
            (self.seg3d_method_combo, "seg3d_method"),
            (self.post_target_combo, "post_target"),
            (self.denoise_combo, "denoise_method"),
            (self.screw_method_combo, "screw_method"),
            (self.recon_method, "recon_method"),
            (self.fdk_kernel_combo, "fdk_kernel"),
            (self.fdk_scan_combo, "fdk_scan"),
        )
        for widget, key in combos:
            if key in params:
                text = str(params[key])
                if key == "filtration":
                    old_filters = {
                        "铝滤过 1mm": ("铝 Al", 1.0),
                        "铜滤过 0.5mm": ("铜 Cu", 0.5),
                        "铝+铜复合滤过": ("铝 Al", 1.0),
                    }
                    if text in old_filters:
                        text, old_thickness = old_filters[text]
                        if "filter_thickness" not in params:
                            self.filter_thickness_spin.setValue(old_thickness)
                widget.setCurrentText(text)
        edits = (
            (self.recon_shape_edit, "recon_shape"),
            (self.recon_spacing_edit, "recon_spacing"),
        )
        for widget, key in edits:
            if key in params:
                widget.setText(str(params[key]))
        if "smooth" in params:
            self.smooth_check.setChecked(bool(params["smooth"]))
        if "recon_solid" in params:
            self.recon_solid_check.setChecked(bool(params["recon_solid"]))
        if "fdk_mar" in params:
            self.fdk_mar_check.setChecked(bool(params["fdk_mar"]))
        if "drr_auto_spacing" in params:
            self.drr_auto_spacing_check.setChecked(bool(params["drr_auto_spacing"]))
        if "calibration_item" in params:
            index = self.calibration_combo.findData(
                str(params["calibration_item"]))
            if index >= 0:
                self.calibration_combo.setCurrentIndex(index)
        if (self.denoise_combo.currentText() == "DictionaryDenoising"
                and any(key in params for key in dictionary_keys)):
            self._rebuild_denoise_param_widgets()

    def manage_presets(self):
        box = QMessageBox(self)
        box.setWindowTitle("参数预设")
        box.setText("保存当前参数，还是加载已有预设？")
        save_button = box.addButton("保存", QMessageBox.ButtonRole.AcceptRole)
        load_button = box.addButton("加载", QMessageBox.ButtonRole.ActionRole)
        box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()

        if clicked is save_button:
            path, _ = QFileDialog.getSaveFileName(
                self, "保存参数预设", self.presets_path, "JSON (*.json)"
            )
            if not path:
                return
            try:
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(self._collect_params(), handle,
                              ensure_ascii=False, indent=2)
            except Exception as exc:
                self._error("保存预设失败：%s" % exc)
                return
            self.status_bar.showMessage("参数预设已保存：%s" % path)
        elif clicked is load_button:
            path, _ = QFileDialog.getOpenFileName(
                self, "加载参数预设", self.presets_path, "JSON (*.json)"
            )
            if not path:
                return
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    self._apply_params(json.load(handle))
            except Exception as exc:
                self._error("加载预设失败：%s" % exc)
                return
            self.status_bar.showMessage("参数预设已加载：%s" % path)

    def closeEvent(self, event):
        if self._batch_thread is not None and self._batch_thread.isRunning():
            self._batch_thread.wait(2000)
        super().closeEvent(event)


