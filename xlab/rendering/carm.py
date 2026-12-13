# -*- coding: utf-8 -*-
"""C 臂几何 VTK 离屏渲染。"""
import numpy as np
from PySide6.QtGui import QImage

from ..deps import (
    VTK_AVAILABLE, SKIMAGE_AVAILABLE, vtk, numpy_to_vtk,
    numpy_to_vtkIdTypeArray, vtk_to_numpy,
)
from ..utils import normalize_to_u8, rotation_from_euler


class CArmRenderer:
    """C 臂几何三维示意图渲染器（VTK 离屏渲染）。"""

    def __init__(self):
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.10, 0.12, 0.15)
        self.window = vtk.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.AddRenderer(self.renderer)
        self.detector_gray = None
        self.anatomy_polydata = None

    def _add_polydata(self, polydata, color, opacity=1.0, specular=0.15):
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(polydata)
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*color)
        prop.SetOpacity(float(opacity))
        prop.SetInterpolationToPhong()
        prop.SetAmbient(0.25)
        prop.SetDiffuse(0.75)
        prop.SetSpecular(float(specular))
        prop.SetSpecularPower(24.0)
        self.renderer.AddActor(actor)
        return actor

    def _add_source(self, source, color, opacity=1.0, specular=0.15):
        source.Update()
        return self._add_polydata(source.GetOutput(), color, opacity, specular)

    def set_detector_image(self, array):
        """设置探测器上显示的 DRR / X 光图像（自动做局部对比度增强）。"""
        if array is None:
            self.detector_gray = None
            return
        data = np.asarray(array, dtype=np.float32)
        gray = normalize_to_u8(data)
        if SKIMAGE_AVAILABLE:
            try:
                from skimage import exposure
                enhanced = exposure.equalize_adapthist(gray, clip_limit=0.01)
                gray = np.clip(enhanced * 255.0, 0, 255).astype(np.uint8)
            except Exception:
                pass
        self.detector_gray = np.ascontiguousarray(gray)

    def set_anatomy_mesh(self, verts, faces):
        """设置悬浮在等中心的解剖表面网格。"""
        if verts is None or faces is None or len(faces) == 0:
            self.anatomy_polydata = None
            return
        verts = np.asarray(verts, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int64)
        verts = verts - (verts.min(axis=0) + verts.max(axis=0)) / 2.0
        verts = verts * 1.6  # 示意图中适当放大解剖结构，便于观察

        points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(np.ascontiguousarray(verts), deep=True))
        ids = np.empty((len(faces), 4), dtype=np.int64)
        ids[:, 0] = 3
        ids[:, 1:] = faces
        cells = vtk.vtkCellArray()
        cells.SetCells(len(faces), numpy_to_vtkIdTypeArray(ids.ravel(), deep=True))
        polydata = vtk.vtkPolyData()
        polydata.SetPoints(points)
        polydata.SetPolys(cells)

        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(polydata)
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOn()
        normals.SplittingOff()
        normals.Update()
        self.anatomy_polydata = normals.GetOutput()

    def _add_detector_image(self, detector, normal, horizontal=None, vertical=None):
        if self.detector_gray is None:
            return
        gray = self.detector_gray[::-1]  # VTK 原点在左下
        height, width = gray.shape

        image = vtk.vtkImageData()
        image.SetDimensions(width, height, 1)
        image.SetSpacing(420.0 / max(width - 1, 1),
                         315.0 / max(height - 1, 1), 1.0)
        image.SetOrigin(-210.0, -157.5, 0.0)
        scalars = numpy_to_vtk(np.ascontiguousarray(gray).reshape(-1),
                               deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
        scalars.SetNumberOfComponents(1)
        image.GetPointData().SetScalars(scalars)

        actor = vtk.vtkImageActor()
        actor.GetMapper().SetInputData(image)
        actor.GetProperty().SetInterpolationTypeToLinear()

        horizontal = np.array([-normal[1], normal[0], 0.0])
        if np.linalg.norm(horizontal) < 1e-6:
            horizontal = np.array([1.0, 0.0, 0.0])
        horizontal = horizontal / np.linalg.norm(horizontal)
        vertical = np.array([0.0, 0.0, 1.0])
        if horizontal is not None and vertical is not None:
            horizontal = np.asarray(horizontal, dtype=np.float64)
            vertical = np.asarray(vertical, dtype=np.float64)
        center = detector + normal * 24.0

        matrix = vtk.vtkMatrix4x4()
        for column, vector in enumerate((horizontal, vertical, normal)):
            matrix.SetElement(0, column, float(vector[0]))
            matrix.SetElement(1, column, float(vector[1]))
            matrix.SetElement(2, column, float(vector[2]))
        matrix.SetElement(0, 3, float(center[0]))
        matrix.SetElement(1, 3, float(center[1]))
        matrix.SetElement(2, 3, float(center[2]))
        actor.SetUserMatrix(matrix)
        self.renderer.AddActor(actor)

    def _add_anatomy(self):
        if self.anatomy_polydata is None:
            return
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(self.anatomy_polydata)
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(0.96, 0.94, 0.90)
        prop.SetInterpolationToPhong()
        prop.SetAmbient(0.22)
        prop.SetDiffuse(0.78)
        prop.SetSpecular(0.25)
        prop.SetSpecularPower(28.0)
        self.renderer.AddActor(actor)

    def _build_scene(self, ssd, sid, angle_deg, det_rx=0.0, det_ry=0.0,
                     det_rz=0.0):
        detector_distance = max(sid - ssd, 50.0)
        theta = np.deg2rad(float(angle_deg))
        normal = np.array([np.sin(theta), -np.cos(theta), 0.0])
        source = normal * ssd
        detector = -normal * detector_distance
        cream = (0.94, 0.93, 0.90)

        # 探测器局部姿态：先机架 Z，再叠加 RX/RY/RZ
        base_horizontal = np.array([-normal[1], normal[0], 0.0])
        if np.linalg.norm(base_horizontal) < 1e-6:
            base_horizontal = np.array([1.0, 0.0, 0.0])
        base_horizontal /= np.linalg.norm(base_horizontal)
        base_vertical = np.array([0.0, 0.0, 1.0])
        detector_rotation = rotation_from_euler(
            (float(det_rx), float(det_ry), float(det_rz))
        )
        image_horizontal = detector_rotation @ base_horizontal
        image_vertical = detector_rotation @ base_vertical
        image_normal = detector_rotation @ normal

        # C 形臂：在 (法向, z) 平面内连接球管与探测器的圆弧
        center = normal * (ssd - sid / 2.0)
        radius = sid / 2.0
        angles = np.linspace(-0.08 * np.pi, 1.08 * np.pi, 120)
        arc_points = (center[None, :]
                      + radius * (np.cos(angles)[:, None] * normal[None, :]
                                  + np.sin(angles)[:, None]
                                  * np.array([0.0, 0.0, 1.0])[None, :]))
        vtk_points = vtk.vtkPoints()
        vtk_points.SetData(numpy_to_vtk(
            np.ascontiguousarray(arc_points, dtype=np.float32), deep=True))
        polyline = vtk.vtkPolyLine()
        polyline.GetPointIds().SetNumberOfIds(len(arc_points))
        for index in range(len(arc_points)):
            polyline.GetPointIds().SetId(index, index)
        cells = vtk.vtkCellArray()
        cells.InsertNextCell(polyline)
        arc_polydata = vtk.vtkPolyData()
        arc_polydata.SetPoints(vtk_points)
        arc_polydata.SetLines(cells)
        tube = vtk.vtkTubeFilter()
        tube.SetInputData(arc_polydata)
        tube.SetRadius(60.0)
        tube.SetNumberOfSides(32)
        tube.Update()
        self._add_polydata(tube.GetOutput(), cream, 1.0, 0.35)

        # 圆弧两端圆角
        for endpoint in (arc_points[0], arc_points[-1]):
            cap = vtk.vtkSphereSource()
            cap.SetRadius(60.0)
            cap.SetCenter(*endpoint)
            cap.SetThetaResolution(32)
            cap.SetPhiResolution(20)
            self._add_source(cap, cream, 1.0, 0.35)

        # 球管外壳（圆润椭球，随机架角度旋转）
        housing = vtk.vtkSphereSource()
        housing.SetRadius(1.0)
        housing.SetThetaResolution(64)
        housing.SetPhiResolution(48)
        housing_transform = vtk.vtkTransform()
        housing_transform.Translate(*source)
        housing_transform.RotateZ(float(angle_deg))
        housing_transform.Scale(210.0, 150.0, 175.0)
        housing_filter = vtk.vtkTransformPolyDataFilter()
        housing_filter.SetInputConnection(housing.GetOutputPort())
        housing_filter.SetTransform(housing_transform)
        housing_filter.Update()
        self._add_polydata(housing_filter.GetOutput(), cream, 1.0, 0.45)

        # 焦点标记
        focal = vtk.vtkSphereSource()
        focal.SetRadius(16.0)
        focal.SetCenter(*(source - normal * 150.0))
        self._add_source(focal, (1.0, 0.58, 0.16), 1.0, 0.4)

        # 探测器外框：按探测器姿态矩阵放置
        panel = vtk.vtkCubeSource()
        panel.SetXLength(450.0)
        panel.SetYLength(22.0)
        panel.SetZLength(340.0)
        panel_matrix = vtk.vtkMatrix4x4()
        for column, vector in enumerate((image_horizontal, image_normal,
                                         image_vertical)):
            panel_matrix.SetElement(0, column, float(vector[0]))
            panel_matrix.SetElement(1, column, float(vector[1]))
            panel_matrix.SetElement(2, column, float(vector[2]))
        panel_matrix.SetElement(0, 3, float(detector[0]))
        panel_matrix.SetElement(1, 3, float(detector[1]))
        panel_matrix.SetElement(2, 3, float(detector[2]))
        panel_transform = vtk.vtkTransform()
        panel_transform.SetMatrix(panel_matrix)
        panel_filter = vtk.vtkTransformPolyDataFilter()
        panel_filter.SetInputConnection(panel.GetOutputPort())
        panel_filter.SetTransform(panel_transform)
        panel_filter.Update()
        self._add_polydata(panel_filter.GetOutput(), (0.86, 0.86, 0.84), 1.0, 0.25)

        # 探测器上贴当前 DRR 图像
        self._add_detector_image(detector, image_normal,
                                 image_horizontal, image_vertical)

        # 等中心悬浮的解剖表面
        self._add_anatomy()

        # 等中心标记
        isocenter = vtk.vtkSphereSource()
        isocenter.SetRadius(8.0)
        isocenter.SetCenter(0.0, 0.0, 0.0)
        self._add_source(isocenter, (0.95, 0.30, 0.30), 1.0, 0.3)

    def render(self, ssd_mm=1000.0, sid_mm=1500.0, angle_deg=0.0,
               width=420, height=420, det_rx=0.0, det_ry=0.0, det_rz=0.0):
        ssd = max(float(ssd_mm), 50.0)
        sid = max(float(sid_mm), ssd + 50.0)
        self.window.SetSize(max(int(width), 64), max(int(height), 64))
        self.renderer.RemoveAllViewProps()
        self._build_scene(ssd, sid, angle_deg, det_rx, det_ry, det_rz)

        # 固定观察方向：从球管一侧偏上方观察，能看到 C 形弧和探测器平面
        position = np.array([-0.95, -1.55, 0.70]) * sid
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(0.0, 0.0, 0.0)
        camera.SetViewUp(0.0, -1.0, 0.0)
        camera.SetPosition(*position)
        self.renderer.ResetCamera()
        camera.Zoom(1.02)
        self.renderer.ResetCameraClippingRange()

        self.window.Render()

        window_to_image = vtk.vtkWindowToImageFilter()
        window_to_image.SetInput(self.window)
        window_to_image.SetScale(1)
        window_to_image.ReadFrontBufferOff()
        window_to_image.Update()
        rendered = window_to_image.GetOutput()
        scalars = rendered.GetPointData().GetScalars()
        if scalars is None:
            raise RuntimeError("C 臂离屏渲染没有输出图像")
        dims = rendered.GetDimensions()
        array = vtk_to_numpy(scalars).reshape(dims[1], dims[0], -1)[::-1]
        rgb = np.ascontiguousarray(array[:, :, :3])
        return QImage(rgb.data, dims[0], dims[1], 3 * dims[0],
                      QImage.Format.Format_RGB888).copy()



