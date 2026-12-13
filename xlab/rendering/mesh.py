# -*- coding: utf-8 -*-
"""三维网格软件渲染与 VTK 离屏渲染。"""
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor, QImage, QLinearGradient, QPainter, QPen, QPolygonF,
)

from ..deps import (
    VTK_AVAILABLE, vtk, numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy,
)
from ..utils import apply_dither


def render_mesh_image(verts, faces, normals, width=800, height=800,
                      azimuth_deg=30.0, elevation_deg=15.0, zoom=1.0,
                      background=(12, 16, 22), antialias=True):
    """软件三维渲染：背面剔除 + 画家算法 + 双光源 Blinn-Phong + 超采样。"""
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    normals = np.asarray(normals, dtype=np.float32)

    out_w, out_h = max(64, int(width)), max(64, int(height))
    supersample = 2 if antialias else 1
    width, height = out_w * supersample, out_h * supersample

    azimuth = np.deg2rad(float(azimuth_deg))
    elevation = np.deg2rad(float(elevation_deg))
    rot_z = np.array([[np.cos(azimuth), -np.sin(azimuth), 0.0],
                      [np.sin(azimuth), np.cos(azimuth), 0.0],
                      [0.0, 0.0, 1.0]], dtype=np.float32)
    rot_x = np.array([[1.0, 0.0, 0.0],
                      [0.0, np.cos(elevation), -np.sin(elevation)],
                      [0.0, np.sin(elevation), np.cos(elevation)]], dtype=np.float32)
    rotation = rot_x @ rot_z

    points = verts @ rotation.T
    center = (points.min(axis=0) + points.max(axis=0)) / 2.0
    points = points - center
    extent = max(float(np.ptp(points[:, 0])), float(np.ptp(points[:, 1])), 1e-6)
    scale = 0.92 * min(width, height) / extent * float(zoom)

    screen_x = width / 2.0 + points[:, 0] * scale
    screen_y = height / 2.0 - points[:, 1] * scale
    depth = points[:, 2]

    triangles = points[faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0],
                            triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(face_normals, axis=1)
    lengths[lengths == 0] = 1.0
    face_normals = face_normals / lengths[:, None]

    # 双光源 + Blinn-Phong 高光 + 边缘轮廓光
    # 若有顶点法线，用三角形三个顶点法线的平均值做平滑着色，减少软件渲染的三角面感
    shading_normals = face_normals
    if (normals is not None and len(normals) == len(verts)
            and len(normals) > 0):
        smooth = normals[faces].mean(axis=1)
        smooth_lengths = np.linalg.norm(smooth, axis=1)
        smooth_lengths[smooth_lengths == 0] = 1.0
        smooth = smooth / smooth_lengths[:, None]
        if np.isfinite(smooth).all():
            shading_normals = smooth.astype(np.float32)

    key_light = np.array([0.38, 0.48, 0.80], dtype=np.float32)
    key_light /= np.linalg.norm(key_light)
    fill_light = np.array([-0.72, 0.28, 0.42], dtype=np.float32)
    fill_light /= np.linalg.norm(fill_light)
    view = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    half_vector = key_light + view
    half_vector /= max(float(np.linalg.norm(half_vector)), 1e-6)

    diffuse_key = np.clip(np.abs(shading_normals @ key_light), 0.0, 1.0)
    diffuse_fill = np.clip(np.abs(shading_normals @ fill_light), 0.0, 1.0)
    specular = np.clip(np.abs(shading_normals @ half_vector), 0.0, 1.0) ** 48.0
    rim = np.clip(1.0 - np.abs(shading_normals[:, 2]), 0.0, 1.0) ** 2
    intensity = (0.10 + 0.66 * diffuse_key + 0.24 * diffuse_fill
                 + 0.35 * specular + 0.16 * rim)
    intensity = np.clip(intensity, 0.0, 1.0)

    face_depth = depth[faces].mean(axis=1)
    facing = face_normals[:, 2]
    if float(np.mean(facing > 0.0)) < 0.35:
        facing = -facing  # 整体绕序相反时翻转判断
    visible = np.where(facing > 0.0)[0]
    if visible.size == 0:
        visible = np.arange(len(faces))
    order = visible[np.argsort(face_depth[visible])]

    image = QImage(width, height, QImage.Format.Format_RGB32)
    painter = QPainter(image)
    try:
        gradient = QLinearGradient(0.0, 0.0, 0.0, float(height))
        top = QColor(min(255, background[0] + 18),
                     min(255, background[1] + 24),
                     min(255, background[2] + 34))
        bottom = QColor(max(0, background[0] - 6),
                        max(0, background[1] - 5),
                        max(0, background[2] - 3))
        gradient.setColorAt(0.0, bottom)
        gradient.setColorAt(0.55, QColor(*background))
        gradient.setColorAt(1.0, top)
        painter.fillRect(image.rect(), gradient)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, bool(antialias))
        painter.setPen(Qt.PenStyle.NoPen)
        base = np.array([236, 226, 206], dtype=np.float32)
        cool = np.array([170, 194, 228], dtype=np.float32)
        for index in order:
            face = faces[index]
            shade = intensity[index]
            tint = 0.05 * diffuse_fill[index]
            color = base * shade + cool * tint
            color = np.clip(color, 0, 255)
            painter.setBrush(QColor(int(color[0]), int(color[1]), int(color[2])))
            painter.drawPolygon(QPolygonF([
                QPointF(float(screen_x[face[0]]), float(screen_y[face[0]])),
                QPointF(float(screen_x[face[1]]), float(screen_y[face[1]])),
                QPointF(float(screen_x[face[2]]), float(screen_y[face[2]])),
            ]))
    finally:
        painter.end()
    if supersample > 1:
        image = image.scaled(out_w, out_h,
                             Qt.AspectRatioMode.IgnoreAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
    return apply_dither(image)



def draw_axes_triad(painter, width, height, azimuth_deg=30.0, elevation_deg=15.0,
                    length=18.0):
    """在绘制设备左下角画 X/Y/Z 三轴指示器（随视图朝向旋转，尺寸紧凑）。"""
    azimuth = np.deg2rad(float(azimuth_deg))
    elevation = np.deg2rad(float(elevation_deg))
    rot_z = np.array([[np.cos(azimuth), -np.sin(azimuth), 0.0],
                      [np.sin(azimuth), np.cos(azimuth), 0.0],
                      [0.0, 0.0, 1.0]])
    rot_x = np.array([[1.0, 0.0, 0.0],
                      [0.0, np.cos(elevation), -np.sin(elevation)],
                      [0.0, np.sin(elevation), np.cos(elevation)]])
    rotation = rot_x @ rot_z

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    box = QRectF(5.0, height - 2.0 * length - 20.0,
                 2.0 * length + 14.0, 2.0 * length + 16.0)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(8, 10, 14, 120))
    painter.drawRoundedRect(box, 5.0, 5.0)

    font = painter.font()
    font.setPointSize(7)
    painter.setFont(font)

    origin = QPointF(box.left() + length + 6.0, box.bottom() - length - 3.0)
    axes = (
        (np.array([1.0, 0.0, 0.0]), QColor(235, 96, 96), "X"),
        (np.array([0.0, 1.0, 0.0]), QColor(104, 205, 128), "Y"),
        (np.array([0.0, 0.0, 1.0]), QColor(104, 164, 244), "Z"),
    )
    for axis, color, name in axes:
        vector = rotation @ axis
        end = QPointF(origin.x() + vector[0] * length,
                      origin.y() - vector[1] * length)
        painter.setPen(QPen(color, 1.6))
        painter.drawLine(origin, end)
        painter.setBrush(color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(end, 1.8, 1.8)
        painter.setPen(color)
        painter.drawText(
            QPointF(end.x() + (2.0 if vector[0] >= 0 else -8.0),
                    end.y() + (-3.0 if vector[1] >= 0 else 9.0)),
            name,
        )
    painter.restore()


class VtkMeshRenderer:
    """基于 VTK 离屏渲染的三维网格渲染器（透视 + Phong + 三点光照）。"""

    def __init__(self, background=(12, 16, 22)):
        self.renderer = vtk.vtkRenderer()
        try:
            self.renderer.GradientBackgroundOn()
            self.renderer.SetBackground(0.012, 0.018, 0.030)
            self.renderer.SetBackground2(0.055, 0.075, 0.105)
        except Exception:
            self.renderer.SetBackground(*(channel / 255.0 for channel in background))
        self.render_window = vtk.vtkRenderWindow()
        self.render_window.SetOffScreenRendering(1)
        try:
            self.render_window.SetMultiSamples(8)
        except Exception:
            pass
        self.render_window.AddRenderer(self.renderer)
        self.actor = None
        self.volume_actor = None
        self.volume_image = None
        self.volume_property = None
        self.volume_array = None
        self.volume_spacing = None
        self.volume_window = (40.0, 400.0)
        self.center = np.zeros(3, dtype=np.float64)
        self.radius = 1.0
        self._ssao = None
        self._ssao_delegate = None
        try:
            self._ssao = vtk.vtkSSAOPass()
            self._ssao.SetKernelSize(64)
            self._ssao.SetBias(0.008)
            self._ssao.SetRadius(10.0)
            self._ssao_delegate = vtk.vtkRenderStepsPass()
            self._ssao.SetDelegatePass(self._ssao_delegate)
            self.renderer.SetPass(self._ssao)
        except Exception:
            self._ssao = None
            self._ssao_delegate = None
        self._setup_lights()

    def _setup_lights(self):
        """三点光照：暖色主光 + 冷色补光 + 暖色轮廓光。"""
        self._fill_light = None
        self._rim_light = None
        try:
            self.renderer.RemoveAllLights()
            key = vtk.vtkLight()
            key.SetLightTypeToHeadlight()
            key.SetColor(1.0, 0.95, 0.88)
            key.SetIntensity(0.78)
            self.renderer.AddLight(key)

            fill = vtk.vtkLight()
            fill.SetLightTypeToSceneLight()
            fill.SetColor(0.52, 0.66, 0.95)
            fill.SetIntensity(0.30)
            self.renderer.AddLight(fill)
            self._fill_light = fill

            rim = vtk.vtkLight()
            rim.SetLightTypeToSceneLight()
            rim.SetColor(1.0, 0.72, 0.46)
            rim.SetIntensity(0.32)
            self.renderer.AddLight(rim)
            self._rim_light = rim
        except Exception:
            pass

    def set_mesh(self, verts, faces, normals):
        self.volume_actor = None
        self.volume_image = None
        self.volume_property = None
        self.volume_array = None
        self.volume_spacing = None
        verts = np.ascontiguousarray(verts, dtype=np.float32)
        faces = np.ascontiguousarray(faces, dtype=np.int64)

        points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(verts, deep=True))

        ids = np.empty((len(faces), 4), dtype=np.int64)
        ids[:, 0] = 3
        ids[:, 1:] = faces
        cells = vtk.vtkCellArray()
        cells.SetCells(len(faces), numpy_to_vtkIdTypeArray(ids.ravel(), deep=True))

        polydata = vtk.vtkPolyData()
        polydata.SetPoints(points)
        polydata.SetPolys(cells)
        if normals is not None and len(normals) == len(verts):
            vtk_normals = numpy_to_vtk(
                np.ascontiguousarray(normals, dtype=np.float32), deep=True
            )
            vtk_normals.SetName("Normals")
            polydata.GetPointData().SetNormals(vtk_normals)

        mapper = vtk.vtkPolyDataMapper()
        mapper.ScalarVisibilityOff()
        surface = None
        if normals is not None and len(normals) == len(verts):
            surface = polydata
        if surface is None:
            # 没有外部法线时统一法线方向
            normals_filter = vtk.vtkPolyDataNormals()
            normals_filter.SetInputData(polydata)
            normals_filter.ConsistencyOn()
            normals_filter.AutoOrientNormalsOn()
            normals_filter.SplittingOff()
            normals_filter.SetFeatureAngle(60.0)
            normals_filter.Update()
            surface = normals_filter.GetOutput()
        mapper.SetInputData(surface)

        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(0.93, 0.90, 0.84)          # 象牙骨色
        prop.SetInterpolationToPhong()
        prop.SetAmbient(0.12)
        prop.SetDiffuse(0.92)
        prop.SetSpecular(0.38)
        prop.SetSpecularPower(52.0)
        try:
            prop.SetAmbientColor(0.14, 0.13, 0.12)
            prop.SetSpecularColor(1.0, 0.97, 0.90)
            prop.BackfaceCullingOn()
        except Exception:
            pass

        self.renderer.RemoveAllViewProps()
        if self._ssao is not None:
            try:
                self.renderer.SetPass(self._ssao)
            except Exception:
                pass
        self.renderer.AddActor(actor)
        self.actor = actor

        bounds = np.asarray(surface.GetBounds(), dtype=np.float64)
        self.center = np.array([
            (bounds[0] + bounds[1]) / 2.0,
            (bounds[2] + bounds[3]) / 2.0,
            (bounds[4] + bounds[5]) / 2.0,
        ])
        self.radius = max(bounds[1] - bounds[0], bounds[3] - bounds[2],
                          bounds[5] - bounds[4]) / 2.0
        if self.radius <= 0:
            self.radius = 1.0
        if self._ssao is not None:
            try:
                self._ssao.SetRadius(self.radius * 0.08)
            except Exception:
                pass


    @staticmethod
    def _volume_transfer(window_center=40.0, window_width=400.0):
        """按窗宽窗位生成组织 + 骨骼体渲染传递函数。

        低窗边界以下透明；窗口内软组织逐渐增加透明度；骨组织接近高窗
        边界/高于窗口时高亮显示。这样拖动窗宽窗位或切换组织窗/骨窗/肺窗
        会直接改变三维体渲染看到的内容。
        """
        center = float(window_center)
        width = max(float(window_width), 1.0)
        low = center - width / 2.0
        high = center + width / 2.0
        # 空气区域强制透明；肺窗的低窗边界截到 -900 HU，避免整个空气背景变成雾。
        effective_low = max(low, -900.0)
        span = max(high - effective_low, 1.0)
        opacity_points = {
            -1000.0: 0.0,
            effective_low: 0.0,
            effective_low + 0.15 * span: 0.012,
            effective_low + 0.35 * span: 0.045,
            effective_low + 0.55 * span: 0.110,
            effective_low + 0.75 * span: 0.320,
            high: 0.760,
            high + 0.20 * span: 0.900,
            high + 0.50 * span: 0.960,
            800.0: 0.760,
            1000.0: 0.900,
            1600.0: 0.950,
        }
        opacity = vtk.vtkPiecewiseFunction()
        previous_alpha = 0.0
        for hu in sorted(opacity_points):
            alpha = max(float(opacity_points[hu]), previous_alpha)
            opacity.AddPoint(float(hu), alpha)
            previous_alpha = alpha

        color = vtk.vtkColorTransferFunction()
        for hu, rgb in (
            (effective_low - 0.2 * span, (0.008, 0.008, 0.012)),
            (effective_low, (0.08, 0.04, 0.03)),
            (effective_low + 0.30 * span, (0.30, 0.12, 0.08)),
            (effective_low + 0.60 * span, (0.66, 0.30, 0.22)),
            (high, (0.96, 0.82, 0.67)),
            (high + 0.40 * span, (1.0, 0.96, 0.88)),
        ):
            color.AddRGBPoint(float(hu), *rgb)
        return color, opacity

    def set_volume(self, volume, spacing, window_center=40.0, window_width=400.0):
        """设置 CT 体渲染（包含软组织和骨组织）。"""
        vol = np.ascontiguousarray(volume, dtype=np.float32)
        if vol.ndim != 3:
            raise ValueError("体渲染需要三维体数据")
        nz, ny, nx = vol.shape
        dz, dy, dx = (float(v) for v in spacing)
        image = vtk.vtkImageData()
        image.SetDimensions(nx, ny, nz)
        image.SetSpacing(dx, dy, dz)
        image.SetOrigin(-(nx - 1) * dx / 2.0,
                        -(ny - 1) * dy / 2.0,
                        -(nz - 1) * dz / 2.0)
        scalars = numpy_to_vtk(vol.ravel(order="C"), deep=True,
                               array_type=vtk.VTK_FLOAT)
        image.GetPointData().SetScalars(scalars)

        mapper = None
        try:
            mapper = vtk.vtkSmartVolumeMapper()
            mapper.SetInputData(image)
            try:
                mapper.SetBlendModeToComposite()
            except Exception:
                pass
            try:
                mapper.SetSampleDistance(0.35)
                mapper.SetAutoAdjustSampleDistances(0)
            except Exception:
                pass
        except Exception:
            mapper = None
        if mapper is None:
            mapper = vtk.vtkFixedPointVolumeRayCastMapper()
            mapper.SetInputData(image)

        color, opacity = self._volume_transfer(window_center, window_width)
        prop = vtk.vtkVolumeProperty()
        prop.SetColor(color)
        prop.SetScalarOpacity(opacity)
        prop.SetInterpolationTypeToLinear()
        prop.ShadeOn()
        prop.SetAmbient(0.22)
        prop.SetDiffuse(0.78)
        prop.SetSpecular(0.18)
        prop.SetSpecularPower(20.0)
        try:
            prop.SetScalarOpacityUnitDistance(0.35)
        except Exception:
            pass
        self.volume_property = prop

        volume_actor = vtk.vtkVolume()
        volume_actor.SetMapper(mapper)
        volume_actor.SetProperty(prop)

        self.renderer.RemoveAllViewProps()
        # SSAO 对体渲染会产生过暗/条纹，体渲染时暂时关闭。
        try:
            self.renderer.SetPass(None)
        except Exception:
            pass
        self.renderer.AddVolume(volume_actor)
        self.actor = None
        self.volume_actor = volume_actor
        self.volume_image = image
        self.volume_array = vol
        self.volume_spacing = tuple(float(v) for v in spacing)
        self.volume_window = (float(window_center), float(window_width))

        bounds = np.asarray(image.GetBounds(), dtype=np.float64)
        self.center = np.array([
            (bounds[0] + bounds[1]) / 2.0,
            (bounds[2] + bounds[3]) / 2.0,
            (bounds[4] + bounds[5]) / 2.0,
        ])
        self.radius = max(bounds[1] - bounds[0],
                          bounds[3] - bounds[2],
                          bounds[5] - bounds[4]) / 2.0
        if self.radius <= 0:
            self.radius = 1.0
        if self._ssao is not None:
            try:
                self._ssao.SetRadius(self.radius * 0.08)
            except Exception:
                pass

    def set_volume_window(self, window_center, window_width):
        """更新体渲染的窗宽窗位传递函数（重建体渲染 actor 以确保刷新）。"""
        self.volume_window = (float(window_center), float(window_width))
        if self.volume_array is None:
            return
        self.set_volume(self.volume_array, self.volume_spacing,
                        window_center, window_width)


    def clear(self):
        self.renderer.RemoveAllViewProps()
        self.actor = None
        self.volume_actor = None
        self.volume_image = None
        self.volume_property = None
        self.volume_array = None
        self.volume_spacing = None

    def _update_lights(self, azimuth_deg, elevation_deg):
        if self._fill_light is None or self._rim_light is None:
            return
        azimuth = np.deg2rad(float(azimuth_deg))
        elevation = np.deg2rad(float(elevation_deg))
        radius = self.radius
        center = self.center
        fill_offset = radius * np.array([
            -1.15 * np.cos(elevation) * np.cos(azimuth),
            -1.15 * np.cos(elevation) * np.sin(azimuth),
            0.85 + 0.35 * np.sin(elevation),
        ])
        rim_offset = radius * np.array([
            0.95 * np.cos(elevation) * np.sin(azimuth),
            -0.95 * np.cos(elevation) * np.cos(azimuth),
            1.25,
        ])
        for light, offset in ((self._fill_light, fill_offset),
                              (self._rim_light, rim_offset)):
            light.SetPosition(*(center + offset))
            light.SetFocalPoint(*center)

    def render(self, width, height, azimuth_deg, elevation_deg, zoom=1.0,
               fast=False):
        output_width = max(64, int(width))
        output_height = max(64, int(height))
        supersample = 1 if fast else 2
        render_width = output_width * supersample
        render_height = output_height * supersample
        self.render_window.SetSize(render_width, render_height)

        camera = self.renderer.GetActiveCamera()
        camera.ParallelProjectionOff()
        camera.SetViewAngle(28.0)
        camera.SetViewUp(0.0, 0.0, 1.0)

        azimuth = np.deg2rad(float(azimuth_deg))
        elevation = np.deg2rad(float(np.clip(elevation_deg, -85.0, 85.0)))
        distance = self.radius * 4.4
        position = self.center + distance * np.array([
            np.cos(elevation) * np.sin(azimuth),
            -np.cos(elevation) * np.cos(azimuth),
            np.sin(elevation),
        ])
        camera.SetPosition(*position)
        camera.SetFocalPoint(*self.center)
        camera.SetDistance(distance / max(float(zoom), 0.05))
        self.renderer.ResetCameraClippingRange()

        self._update_lights(azimuth_deg, elevation_deg)
        self.render_window.Render()

        window_to_image = vtk.vtkWindowToImageFilter()
        window_to_image.SetInput(self.render_window)
        window_to_image.SetScale(1)
        window_to_image.ReadFrontBufferOff()
        window_to_image.Update()
        rendered = window_to_image.GetOutput()
        scalars = rendered.GetPointData().GetScalars()
        if scalars is None:
            raise RuntimeError("VTK 离屏渲染没有输出图像")
        dims = rendered.GetDimensions()
        array = vtk_to_numpy(scalars).reshape(dims[1], dims[0], -1)[::-1]
        rgb = np.ascontiguousarray(array[:, :, :3]).astype(np.int16)

        # 轻微暗角，让轮廓更有立体感
        height_px, width_px = rgb.shape[:2]
        yy, xx = np.mgrid[0:height_px, 0:width_px]
        nx = (xx - width_px / 2.0) / max(width_px / 2.0, 1.0)
        ny = (yy - height_px / 2.0) / max(height_px / 2.0, 1.0)
        vignette = 1.0 - 0.16 * np.clip((nx * nx + ny * ny) / 2.0, 0.0, 1.0)
        rgb = np.clip(rgb * vignette[:, :, None], 0, 255).astype(np.uint8)

        # 个别离屏驱动不支持 SSAO 时输出全黑，自动关闭并重绘一次
        if self._ssao is not None and float(np.mean(rgb)) < 1.0:
            self._ssao = None
            try:
                self.renderer.SetPass(None)
            except Exception:
                pass
            return self.render(width, height, azimuth_deg, elevation_deg,
                               zoom, fast=fast)

        image = QImage(rgb.data, dims[0], dims[1], 3 * dims[0],
                       QImage.Format.Format_RGB888).copy()
        if supersample > 1:
            image = image.scaled(output_width, output_height,
                                 Qt.AspectRatioMode.IgnoreAspectRatio,
                                 Qt.TransformationMode.SmoothTransformation)
        return apply_dither(image)



