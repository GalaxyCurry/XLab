import sys
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QDockWidget, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QLabel, QSlider, QPushButton, QFileDialog, QStatusBar, QToolBar,
    QGraphicsView, QGraphicsScene, QTabWidget, QComboBox, QDoubleSpinBox,
    QListWidget, QListWidgetItem, QCheckBox, QProgressBar, QSplitter, QFrame
)
from PySide6.QtCore import Qt, QSize, QThread, Signal
from PySide6.QtGui import QAction, QImage, QPixmap

# VTK三维渲染依赖（需安装 pip install vtk）
try:
    from vtkmodules.qt.QVTKRenderWidget import QVTKRenderWidget
    import vtk
    VTK_AVAILABLE = True
except ImportError:
    VTK_AVAILABLE = False


class AlgorithmThread(QThread):
    """后台算法线程，避免界面卡顿"""
    finished = Signal(str)
    progress = Signal(int)

    def __init__(self, func, *args, **kwargs):
        super().__init__()
        self.func = func
        self.args = args
        self.kwargs = kwargs

    def run(self):
        try:
            result = self.func(*self.args, **self.kwargs)
            self.finished.emit("完成")
        except Exception as e:
            self.finished.emit(f"错误: {str(e)}")


class MedSimMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("医学影像仿真与分割工具")
        self.resize(1440, 900)

        # 全局数据存储
        self.current_ct = None       # 三维CT数据
        self.current_drr = None      # DRR二维图像
        self.current_seg2d = None    # 二维分割结果
        self.current_seg3d = None    # 三维分割结果
        self.layer_items = {}        # 图层管理项

        # 初始化界面
        self._create_menus()
        self._create_toolbar()
        self._create_central_view()
        self._create_left_dock()     # 左侧功能面板
        self._create_right_dock()    # 右侧层管理器
        self._create_status_bar()

    # ===================== 顶部菜单与工具栏 =====================
    def _create_menus(self):
        menu_bar = self.menuBar()

        # 文件菜单
        file_menu = menu_bar.addMenu("文件")
        file_menu.addAction("导入DICOM序列", self.import_dicom)
        file_menu.addAction("导入NIfTI文件", self.import_nifti)
        file_menu.addSeparator()
        file_menu.addAction("导出影像/模型", self.export_result)
        file_menu.addAction("批量导出DRR序列", self.batch_export_drr)
        file_menu.addSeparator()
        file_menu.addAction("退出", self.close)

        # 视图菜单
        view_menu = menu_bar.addMenu("视图")
        view_menu.addAction("重置二维视图", self.reset_2d_view)
        view_menu.addAction("重置三维视图", self.reset_3d_view)
        view_menu.addAction("四视图布局", self.set_four_view)
        view_menu.addAction("单视图最大化", self.set_single_view)

        # 工具菜单
        tool_menu = menu_bar.addMenu("工具")
        tool_menu.addAction("参数预设管理", self.manage_presets)
        tool_menu.addAction("测量工具", self.enable_measure)

    def _create_toolbar(self):
        toolbar = QToolBar("主工具栏", self)
        toolbar.setIconSize(QSize(24, 24))
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        toolbar.addAction("导入数据", self.import_dicom)
        toolbar.addSeparator()
        toolbar.addAction("生成DRR", self.run_drr)
        toolbar.addAction("三维重建", self.run_3d_recon)
        toolbar.addAction("骨骼分割", self.run_bone_seg)
        toolbar.addSeparator()
        toolbar.addAction("导出结果", self.export_result)

    # ===================== 中央多视图显示区 =====================
    def _create_central_view(self):
        splitter = QSplitter(Qt.Vertical)

        # 上方：二维图像视图
        self.scene_2d = QGraphicsScene(self)
        self.view_2d = QGraphicsView(self.scene_2d)
        self.view_2d.setDragMode(QGraphicsView.ScrollHandDrag)
        self.view_2d.setRenderHint(Qt.SmoothPixmapTransform)
        self.view_2d.setFrameShape(QFrame.NoFrame)

        # 下方：三维渲染视图
        if VTK_AVAILABLE:
            self.vtk_widget = QVTKRenderWidget()
            self.renderer = vtk.vtkRenderer()
            self.renderer.SetBackground(0.1, 0.1, 0.15)
            self.vtk_widget.GetRenderWindow().AddRenderer(self.renderer)
            self.interactor = self.vtk_widget.GetRenderWindow().GetInteractor()
            # 轨道交互风格
            style = vtk.vtkInteractorStyleTrackballCamera()
            self.interactor.SetInteractorStyle(style)
        else:
            self.vtk_widget = QLabel("未安装VTK，三维视图不可用\n请执行 pip install vtk")
            self.vtk_widget.setAlignment(Qt.AlignCenter)
            self.vtk_widget.setStyleSheet("background-color: #f0f0f0; color: #666;")

        splitter.addWidget(self.view_2d)
        splitter.addWidget(self.vtk_widget)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)

    # ===================== 左侧功能面板（选项卡式） =====================
    def _create_left_dock(self):
        dock = QDockWidget("功能面板", self)
        dock.setAllowedAreas(Qt.LeftDockWidgetArea)
        dock.setFeatures(QDockWidget.DockMovable)
        dock.setMinimumWidth(320)

        self.tab_widget = QTabWidget()
        self.tab_widget.addTab(self._tab_drr(), "DRR成像")
        self.tab_widget.addTab(self._tab_phantom(), "模体仿真")
        self.tab_widget.addTab(self._tab_spectrum(), "能谱仿真")
        self.tab_widget.addTab(self._tab_segment(), "图像分割")
        self.tab_widget.addTab(self._tab_3d(), "三维重建")

        dock.setWidget(self.tab_widget)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)

    # --- DRR成像选项卡 ---
    def _tab_drr(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # 成像几何
        geo_group = QGroupBox("成像几何参数")
        geo_layout = QVBoxLayout()

        self.ssd_spin = QDoubleSpinBox()
        self.ssd_spin.setRange(500, 2000)
        self.ssd_spin.setValue(1000)
        self.ssd_spin.setSuffix(" mm")
        geo_layout.addWidget(QLabel("源皮距 (SSD):"))
        geo_layout.addWidget(self.ssd_spin)

        self.sid_spin = QDoubleSpinBox()
        self.sid_spin.setRange(800, 2500)
        self.sid_spin.setValue(1500)
        self.sid_spin.setSuffix(" mm")
        geo_layout.addWidget(QLabel("源像距 (SID):"))
        geo_layout.addWidget(self.sid_spin)

        self.angle_spin = QDoubleSpinBox()
        self.angle_spin.setRange(-180, 180)
        self.angle_spin.setValue(0)
        self.angle_spin.setSuffix(" °")
        geo_layout.addWidget(QLabel("机架旋转角度:"))
        geo_layout.addWidget(self.angle_spin)

        geo_group.setLayout(geo_layout)
        layout.addWidget(geo_group)

        # 图像参数
        img_group = QGroupBox("图像参数")
        img_layout = QVBoxLayout()
        self.drr_size_combo = QComboBox()
        self.drr_size_combo.addItems(["512x512", "1024x1024", "2048x2048"])
        img_layout.addWidget(QLabel("输出分辨率:"))
        img_layout.addWidget(self.drr_size_combo)
        img_group.setLayout(img_layout)
        layout.addWidget(img_group)

        # 操作按钮
        btn_drr = QPushButton("生成 DRR 影像")
        btn_drr.setStyleSheet("QPushButton { padding: 10px; font-weight: bold; }")
        btn_drr.clicked.connect(self.run_drr)
        layout.addWidget(btn_drr)

        btn_batch = QPushButton("批量生成角度序列")
        btn_batch.clicked.connect(self.batch_drr)
        layout.addWidget(btn_batch)

        layout.addStretch()
        return widget

    # --- 模体仿真选项卡 ---
    def _tab_phantom(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        phantom_group = QGroupBox("模体类型")
        phantom_layout = QVBoxLayout()
        self.phantom_combo = QComboBox()
        self.phantom_combo.addItems([
            "Shepp-Logan 头部模体", "Catphan 质控模体",
            "数字骨盆模体", "均匀水模体", "自定义模体"
        ])
        phantom_layout.addWidget(self.phantom_combo)
        phantom_group.setLayout(phantom_layout)
        layout.addWidget(phantom_group)

        param_group = QGroupBox("模体参数")
        param_layout = QVBoxLayout()
        self.phantom_size_spin = QDoubleSpinBox()
        self.phantom_size_spin.setRange(100, 500)
        self.phantom_size_spin.setValue(200)
        self.phantom_size_spin.setSuffix(" mm")
        param_layout.addWidget(QLabel("模体直径:"))
        param_layout.addWidget(self.phantom_size_spin)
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

        self.kv_spin = QDoubleSpinBox()
        self.kv_spin.setRange(40, 150)
        self.kv_spin.setValue(80)
        self.kv_spin.setSuffix(" kVp")
        spec_layout.addWidget(QLabel("管电压:"))
        spec_layout.addWidget(self.kv_spin)

        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["无滤过", "铝滤过 1mm", "铜滤过 0.5mm", "铝+铜复合滤过"])
        spec_layout.addWidget(QLabel("附加滤过:"))
        spec_layout.addWidget(self.filter_combo)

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

    # --- 图像分割选项卡 ---
    def _tab_segment(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        mode_group = QGroupBox("分割模式")
        mode_layout = QVBoxLayout()
        self.seg_mode_combo = QComboBox()
        self.seg_mode_combo.addItems(["二维X光骨骼分割", "三维CT骨组织分割"])
        mode_layout.addWidget(self.seg_mode_combo)
        mode_group.setLayout(mode_layout)
        layout.addWidget(mode_group)

        method_group = QGroupBox("分割算法")
        method_layout = QVBoxLayout()
        self.seg_method_combo = QComboBox()
        self.seg_method_combo.addItems(["阈值分割", "区域生长", "深度学习模型", "手动勾画"])
        method_layout.addWidget(self.seg_method_combo)
        method_group.setLayout(method_layout)
        layout.addWidget(method_group)

        thresh_group = QGroupBox("阈值参数")
        thresh_layout = QVBoxLayout()
        self.thresh_min = QDoubleSpinBox()
        self.thresh_min.setRange(-1000, 3000)
        self.thresh_min.setValue(200)
        self.thresh_min.setSuffix(" HU")
        thresh_layout.addWidget(QLabel("下限阈值:"))
        thresh_layout.addWidget(self.thresh_min)
        thresh_group.setLayout(thresh_layout)
        layout.addWidget(thresh_group)

        btn_seg = QPushButton("执行骨骼分割")
        btn_seg.setStyleSheet("QPushButton { padding: 10px; font-weight: bold; }")
        btn_seg.clicked.connect(self.run_bone_seg)
        layout.addWidget(btn_seg)

        btn_refine = QPushButton("分割结果后处理")
        btn_refine.clicked.connect(self.refine_segment)
        layout.addWidget(btn_refine)

        layout.addStretch()
        return widget

    # --- 三维重建选项卡 ---
    def _tab_3d(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        method_group = QGroupBox("重建方式")
        method_layout = QVBoxLayout()
        self.recon_method = QComboBox()
        self.recon_method.addItems(["面绘制 (Marching Cubes)", "体绘制 (VR)", "多平面重建 (MPR)"])
        method_layout.addWidget(self.recon_method)
        method_group.setLayout(method_layout)
        layout.addWidget(method_group)

        param_group = QGroupBox("重建参数")
        param_layout = QVBoxLayout()
        self.recon_thresh = QDoubleSpinBox()
        self.recon_thresh.setRange(-1000, 3000)
        self.recon_thresh.setValue(150)
        self.recon_thresh.setSuffix(" HU")
        param_layout.addWidget(QLabel("骨阈值:"))
        param_layout.addWidget(self.recon_thresh)

        self.smooth_check = QCheckBox("启用表面平滑")
        self.smooth_check.setChecked(True)
        param_layout.addWidget(self.smooth_check)
        param_group.setLayout(param_layout)
        layout.addWidget(param_group)

        btn_recon = QPushButton("执行三维重建")
        btn_recon.setStyleSheet("QPushButton { padding: 10px; font-weight: bold; }")
        btn_recon.clicked.connect(self.run_3d_recon)
        layout.addWidget(btn_recon)

        layout.addStretch()
        return widget

    # ===================== 右侧层管理器 =====================
    def _create_right_dock(self):
        dock = QDockWidget("图层管理", self)
        dock.setAllowedAreas(Qt.RightDockWidgetArea)
        dock.setFeatures(QDockWidget.DockMovable)
        dock.setMinimumWidth(200)

        self.layer_list = QListWidget()
        dock.setWidget(self.layer_list)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)

    # ===================== 底部状态栏 =====================
    def _create_status_bar(self):
        self.status_bar = QStatusBar()
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setMaximumWidth(200)

        self.status_bar.addPermanentWidget(self.progress_bar)
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪 | 请导入影像数据")

    # ===================== 核心功能接口（预留算法接入） =====================
    # 数据导入
    def import_dicom(self):
        path = QFileDialog.getExistingDirectory(self, "选择DICOM序列文件夹")
        if path:
            self.status_bar.showMessage(f"正在加载DICOM: {path}")
            # 接入 pydicom / SimpleITK 读取逻辑
            self._add_layer("原始CT数据")
            self.status_bar.showMessage("DICOM加载完成")

    def import_nifti(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择NIfTI文件", "", "NIfTI (*.nii *.nii.gz)")
        if path:
            self.status_bar.showMessage(f"已导入NIfTI: {path}")
            self._add_layer("原始CT数据")

    # DRR功能
    def run_drr(self):
        self.status_bar.showMessage("正在生成DRR影像...")
        self.progress_bar.setVisible(True)
        # 接入 VTK RayCast / SimpleITK 投影算法
        # 计算完成后调用 self._show_2d_image(drr_array)
        self._add_layer("DRR影像")
        self.status_bar.showMessage("DRR生成完成")
        self.progress_bar.setVisible(False)

    def batch_drr(self):
        self.status_bar.showMessage("正在批量生成DRR序列...")
        # 接入角度循环生成逻辑

    # 模体仿真
    def generate_phantom(self):
        self.status_bar.showMessage("正在生成数字模体...")
        # 接入 SimpleITK 解析模体生成 / 数字体模加载
        self._add_layer("数字模体")
        self.status_bar.showMessage("模体生成完成")

    # 能谱仿真
    def generate_spectrum(self):
        self.status_bar.showMessage("正在计算能谱曲线...")
        # 接入 spekpy 能谱计算库

    def run_spectral_drr(self):
        self.status_bar.showMessage("正在生成能谱DRR...")
        # 结合能谱权重的多能DRR计算

    # 骨骼分割
    def run_bone_seg(self):
        mode = self.seg_mode_combo.currentText()
        self.status_bar.showMessage(f"正在执行{mode}...")
        self.progress_bar.setVisible(True)
        # 二维：OpenCV/ITK阈值 / ONNX深度学习推理
        # 三维：ITK区域生长 / 形态学处理
        self._add_layer("骨骼分割结果")
        self.status_bar.showMessage("分割完成")
        self.progress_bar.setVisible(False)

    def refine_segment(self):
        self.status_bar.showMessage("正在后处理分割结果...")
        # 形态学开闭运算、连通域分析、平滑

    # 三维重建
    def run_3d_recon(self):
        if not VTK_AVAILABLE:
            self.status_bar.showMessage("错误：未安装VTK，无法三维重建")
            return
        self.status_bar.showMessage("正在执行三维重建...")
        self.progress_bar.setVisible(True)
        # 接入 VTK MarchingCubes / GPUVolumeRayCastMapper
        self._add_layer("三维重建模型")
        self.status_bar.showMessage("三维重建完成")
        self.progress_bar.setVisible(False)

    # 导出功能
    def export_result(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "导出结果", "",
            "PNG图像 (*.png);;DICOM (*.dcm);;STL模型 (*.stl);;NIfTI (*.nii)"
        )
        if path:
            self.status_bar.showMessage(f"已导出至: {path}")

    # ===================== 辅助工具函数 =====================
    def _show_2d_image(self, array: np.ndarray):
        """numpy数组转QImage显示到2D视图"""
        # 归一化到0-255
        arr = ((array - array.min()) / (array.max() - array.min()) * 255).astype(np.uint8)
        h, w = arr.shape
        qimg = QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
        self.scene_2d.clear()
        self.scene_2d.addPixmap(QPixmap.fromImage(qimg))
        self.scene_2d.setSceneRect(0, 0, w, h)

    def _add_layer(self, name: str):
        """添加图层到管理器"""
        item = QListWidgetItem()
        checkbox = QCheckBox(name)
        checkbox.setChecked(True)
        self.layer_list.addItem(item)
        self.layer_list.setItemWidget(item, checkbox)
        self.layer_items[name] = checkbox

    def reset_2d_view(self):
        self.view_2d.fitInView(self.scene_2d.sceneRect(), Qt.KeepAspectRatio)

    def reset_3d_view(self):
        if VTK_AVAILABLE:
            self.renderer.ResetCamera()
            self.vtk_widget.GetRenderWindow().Render()

    def set_four_view(self):
        """切换四视图布局（可扩展）"""
        pass

    def set_single_view(self):
        """切换单视图最大化"""
        pass

    def manage_presets(self):
        """参数预设管理"""
        pass

    def enable_measure(self):
        """启用测量工具"""
        pass

    def batch_export_drr(self):
        """批量导出DRR"""
        pass


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MedSimMainWindow()
    window.show()
    sys.exit(app.exec())
