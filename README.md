# XLab 医学影像仿真与分割工具

一个可运行的 PySide6 桌面程序：在原有界面骨架基础上补齐了真正可执行的算法。

## 运行

```powershell
D:\Anaconda\envs\xlab\python.exe App.py
```

或在 VS Code 中选择 `xlab` 解释器后直接按 F5 / 点运行。若依赖缺失：

```powershell
D:\Anaconda\envs\xlab\python.exe -m pip install -r requirements.txt
```

## 已实现功能

| 功能 | 说明 |
| --- | --- |
| 数字体模 | 三维 Shepp-Logan、Catphan、骨盆、均匀水/自定义模体，直接生成 HU 体数据；视场、X/Y/Z 尺寸、旋转角、内部结构尺寸、骨/软组织 HU、体素分辨率均可自行输入 |
| DRR 成像 | 平行束射线积分投影，支持 SSD/SID 放大、机架角度、自定义输出宽高、探测器像素间距 X/Y、探测器偏移 X/Y，以及探测器 RX/RY/RZ 三轴姿态，可自动铺满视场 |
| 批量 DRR | 后台线程生成 -90°~+90° 角度序列并输出 PNG，探测器姿态同样生效 |
| 能谱仿真 | spekpy 计算 X 射线能谱（含 2.5 mm Al 固有滤过），附加滤过材料（Al/Cu/Sn/Pb/Ti/Fe/W/水/PMMA/骨）与厚度可自由选择和输入 |
| 能谱 DRR | 能谱分带加权 + 探测器信号域叠加，体现束硬化；滤过材料/厚度和探测器姿态参与计算 |
| 骨骼分割 | 二维 Otsu / 区域生长；三维 HU 阈值；形态学后处理（保留薄骨壳） |
| 三维重建 | 默认体渲染显示软组织 + 骨组织，可切换 Marching Cubes 面绘制 / MIP；透视相机、三点光照、SSAO、2× 超采样；鼠标左键拖动旋转、滚轮缩放 |
| 窗口选择 | 三维渲染参数提供组织窗、骨窗、肺窗三种窗宽窗位预设，并支持自定义滑块 |
| 锥形束 FDK | 三维重建页提供 FDK 参数：滤波核、短扫描/环扫描、MAR、降噪后处理；`xlab.cbct.FDKConfig`/`fdk_reconstruct` 接口已就绪，算法可后续接入 Python 或 C++ |
| 多视图 | 横断面 / 冠状面 / 矢状面 / 三维 四格布局；每个切面右侧有垂直拖拉条，视图下方显示层面文字；滚轮翻层、点击定位、十字线联动；三视图十字线端点的黄色圆点可直接拖动旋转，三视图同步倾斜（当前视图图像保持不动，十字线转动） |
| MPR | “MPR 多平面”面板：三层定位、可切换为三维重建后的重采样网格，和十字线联动；窗宽窗位在三维重建页统一设置 |
| 任意角度 MPR | “路径 / 斜切 MPR”三视图：沿路径 1、沿路径 2、垂直路径截面；点两个点即可对齐任意植入路径，也可拖动/滑块旋转 |
| 重建尺寸 | 三维重建页可自行输入任意体素上限，并可填写输出分辨率 X×Y×Z 与输出体素间距 X×Y×Z |
| C 臂示意 | 右侧“C臂几何”面板：白色 C 形臂、圆润球管外壳、探测器贴当前 DRR、悬浮解剖表面；无检查床，随 SSD/SID/机架角度和探测器 RX/RY/RZ 更新 |
| 坐标系 | 三维视图和 C 臂视图左下角显示紧凑的 X/Y/Z 三轴指示器（随视图朝向旋转） |
| 结果导出 | PNG、二进制 STL、NIfTI、DICOM 二次采集 |
| 数据导入 | DICOM 序列（pydicom，自动排序与 HU 换算）、NIfTI（nibabel） |
| 辅助工具 | 两点测距、参数预设保存/加载、单视图/多视图布局 |

未导入数据时，点击“生成 DRR / 骨骼分割 / 三维重建”会自动生成演示体模，
因此程序开箱即可跑通完整流程。

## 代码结构

`App.py` 现在只是入口和向后兼容门面；实际代码按模块拆分：

```text
xlab/
├── deps.py            可选依赖检测（scipy/skimage/pydicom/nibabel/spekpy/VTK）
├── constants.py       HU 常量、标准 Shepp-Logan 参数
├── accel.py           C/C++ 动态库加速后端注册表
├── utils.py           旋转、斜切、重采样、图像工具
├── phantom.py         数字体模生成
├── fileio.py          DICOM/NIfTI 读取，PNG/STL/NIfTI/DICOM 导出
├── drr.py             DRR 投影、探测器姿态、批量角度序列
├── spectrum.py        能谱、附加滤过、能谱 DRR
├── segmentation.py    Otsu/区域生长/形态学后处理
├── reconstruction.py  Marching Cubes
├── cbct.py            锥形束 FDK 参数/FDK 接口
├── plotting.py        能谱曲线绘制
├── threads.py         Qt 后台算法线程
├── rendering/
│   ├── slice_image.py 切面图像合成
│   ├── mesh.py        三维软件渲染 + VTK 离屏渲染
│   └── carm.py        C 臂几何渲染
├── widgets/
│   ├── slice_view.py  正交三视图
│   ├── oblique_view.py 斜切视图
│   ├── measure_view.py 二维测量视图
│   ├── mesh_view.py   三维网格视图
│   └── carm_view.py   C 臂面板
└── ui/
    ├── main_window.py 主窗口
    └── main.py        QApplication 入口
```

原来的 `import App`、`python App.py`、`App.build_demo_volume(...)` 等
用法继续可用；新代码建议直接从 `xlab.*` 模块导入。

安装为可编辑包（可选）：

```bash
pip install -e .
pip install -e ".[vtk]"   # 需要三维 VTK 渲染时
xlab                       # 通过 pyproject 入口启动
```

## C/C++ 动态库加速

算法模块提供统一入口：

- `xlab.drr.drr_project`
- `xlab.reconstruction.marching_cubes_mesh`
- `xlab.utils.resample_volume`
- `xlab.cbct.fdk_reconstruct`（FDK 锥形束重建接口）

默认调用纯 Python 实现。后续可以用 `ctypes` 包装 C++ 动态库并注册同名函数：

```python
from xlab.accel import accelerator

accelerator.load_library("xlab_native.dll")   # 或设置 XLAB_NATIVE_LIB

def drr_wrapper(volume, spacing, **kwargs):
    # 在这里把 numpy 数组转成 C++ 指针、调用动态库、再转回 numpy
    ...

accelerator.register("drr_project", drr_wrapper)
```

注册后，原有 UI 和算法调用不需要改参数；没有注册时自动回退 Python 实现。
需要临时绕过原生实现时，可给这三个函数传 `use_native=False`。

## 说明

- 体数据约定为 `(z, y, x)`，DRR 为沿 `y` 方向的射线积分，显示为线积分图（骨亮）。
- 中央区域分为两个选项卡：“三视图 / 三维”（2×2 四格，可拖动分隔条调整大小）与“DRR / 能谱”（DRR、能谱曲线、二维分割结果显示在这里）。
- “重建体素上限”是等值面提取前的降采样上限，可直接输入任意整数，实际分辨率不会超过原始体数据；值越小重建越快。
- 三维重建的“闭合内部空腔”会先闭运算补住体素级缺口、填充封闭骨腔，再做高斯平滑，得到连续光滑的外表面；不勾选时保留骨壳内表面，但薄壳可能更粗糙。
- “启用表面平滑”不再使用容易产生内外表面条纹的距离场，而是单层高斯等值面，因此骨表面更光滑；如需保留原始骨小梁细节可关闭。
- “输出分辨率 X×Y×Z”和“输出体素间距 X×Y×Z”按 X、Y、Z 顺序填写，可只填其中一个（另一个按视场不变自动推算）；两者共同决定重建视场，留空则沿用原始体数据。
- DRR 勾选“自动像素间距（铺满视场）”时按方形像素自动取间距；取消后可手填像素间距 X/Y 和探测器偏移 X/Y（mm）。
- 探测器 RX/RY/RZ 三个姿态角叠加在机架旋转之后，用于模拟探测器俯仰、偏航和面内旋转；批量 DRR、能谱 DRR 和 C 臂示意图都会同步使用。
- 能谱附加滤过由“材料 + 厚度”组成，材料可选 Al/Cu/Sn/Pb/Ti/Fe/W/水/PMMA/骨，厚度为 0 表示不加附加滤过；2.5 mm Al 固有滤过始终保留。
- 数据导入不依赖 ITK：DICOM 使用 pydicom（支持子文件夹扫描），NIfTI 使用 nibabel；若遇到压缩 DICOM，可额外安装 `pylibjpeg`。
- 模体仿真中的视场、左右径/前后径/高度、绕 Z 旋转角、内部结构尺寸、骨/软组织 HU 和体素分辨率 X/Y/Z 都可以直接输入；Shepp-Logan 会按 X/Y/Z 尺寸缩放标准头部，其余模体按椭球体生成。
- MPR 默认使用原始 CT；勾选“MPR 使用三维重建数据”后切换到重建时的输出分辨率/间距网格。
- 三视图每个切面右侧的垂直滑条可直接拖到目标层，视图下方的层号会同步更新。三视图十字线端点的黄色圆点可拖动旋转：当前视图的图像保持不动、十字线转动，另外两个视图随之倾斜；进入斜切状态后垂直滑条改为沿法向的偏移（mm），滚轮可按 2 mm 步进，标签同步显示 RX/RY/RZ 与偏移。
- 窗宽/窗位控件位于“三维重建 → 三维渲染参数”，提供组织窗、骨窗、肺窗三个预设和自定义滑块；同时作用于三视图、斜切面以及三维体渲染的透明度传递函数。
- 三维重建页分为“重建参数（锥形束 FDK）”和“三维渲染参数”两组：前者包含滤波核、短扫描/环扫描、MAR、降噪后处理、输出体素上限/分辨率/间距；后者包含渲染方式、等值面阈值、窗口选择与窗宽窗位、表面平滑和空腔闭合。
- 三维渲染默认使用体渲染，传递函数同时显示软组织和骨组织；需要只观察骨表面时可切换“面绘制 (Marching Cubes)”。
- 窗宽/窗位使用滑块拖动，右侧实时显示当前 HU 数值；任意角度 MPR 支持鼠标拖动旋转或 RX/RY/RZ 滑块精确设定。
- 查看植入路径：在 MPR 面板点击“路径拾取（在视图中点两个点）”，然后在“路径 / 斜切 MPR”任一视图中点击起点 A 与终点 B，三个斜切视图会自动对齐到 A→B 方向；“沿路径 1/2”用于观察路径全长，“垂直路径”用于观察截面。
- 路径 / 斜切三视图为 2×2 布局：沿路径 1、沿路径 2、垂直路径截面 + 操作说明；同样支持拖动旋转、滚轮翻层、单击移动公共中心、窗宽窗位调整。
- 窗口标题固定为 `XLAB`。
- VTK 仅用于离屏渲染核心（不依赖 `vtkmodules.qt`，兼容不同 VTK 版本）；缺失时自动回退软件渲染。三维显示使用透视相机、暖色主光 + 冷色补光 + 轮廓光、SSAO 环境和 2× 超采样；体渲染使用组织/骨骼传递函数，面渲染使用 Phong 光照。
- `App_backup.py` 是改造前的原始界面骨架，便于对比。
