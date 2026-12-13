# -*- coding: utf-8 -*-
"""DICOM/NIfTI 读取以及 PNG/STL/NIfTI/DICOM 导出。"""
import glob
import os

import numpy as np
from PySide6.QtGui import QImage

from .deps import (
    PYDICOM_AVAILABLE, pydicom, NIBABEL_AVAILABLE, nib,
)
from .utils import normalize_to_u8


# ============================ 数据导入 ============================
def load_dicom_series(folder):
    """读取 DICOM 序列并重建成 (z, y, x) 的 HU 体数据。"""
    if not PYDICOM_AVAILABLE:
        raise RuntimeError("未安装 pydicom，无法读取 DICOM（pip install pydicom）")

    slices = []
    for path in sorted(glob.glob(os.path.join(folder, "**", "*"), recursive=True)):
        if not os.path.isfile(path):
            continue
        try:
            ds = pydicom.dcmread(path, force=True)
        except Exception:
            continue
        if not hasattr(ds, "PixelData"):
            continue
        slices.append(ds)
    if not slices:
        raise RuntimeError("该文件夹中未找到可读取的 DICOM 图像")

    def _position(ds):
        ipp = getattr(ds, "ImagePositionPatient", None)
        if ipp is not None and len(ipp) >= 3:
            return float(ipp[2])
        return float(getattr(ds, "InstanceNumber", 0))

    slices.sort(key=_position)

    volume = []
    for ds in slices:
        pixels = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
        volume.append(pixels * slope + intercept)
    volume = np.stack(volume).astype(np.float32)

    pixel_spacing = getattr(slices[0], "PixelSpacing", [1.0, 1.0])
    dy, dx = float(pixel_spacing[0]), float(pixel_spacing[1])
    if len(slices) > 1:
        z_positions = sorted(_position(ds) for ds in slices)
        differences = np.diff(z_positions)
        differences = differences[differences > 1e-6]
        dz = float(np.median(differences)) if differences.size else 1.0
    else:
        dz = float(getattr(slices[0], "SliceThickness", 1.0) or 1.0)
    return volume, (dz, dy, dx)


def load_nifti_file(path):
    """读取 NIfTI 并转成 (z, y, x) 体数据。"""
    if not NIBABEL_AVAILABLE:
        raise RuntimeError("未安装 nibabel，无法读取 NIfTI（pip install nibabel）")
    image = nib.load(path)
    data = np.asarray(image.dataobj, dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    # nibabel 采用 (x, y, z)，这里转置为 (z, y, x)
    volume = np.ascontiguousarray(np.transpose(data, (2, 1, 0)))
    zooms = image.header.get_zooms()
    spacing = (float(zooms[2]), float(zooms[1]), float(zooms[0]))
    return volume, spacing




def write_binary_stl(path, verts, faces):
    """把三角网格写成二进制 STL（毫米单位）。"""
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    triangles = verts[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0],
                       triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths == 0] = 1.0
    normals = normals / lengths[:, None]

    record = np.zeros(len(faces), dtype=[
        ("normal", "<f4", (3,)),
        ("vertices", "<f4", (3, 3)),
        ("attr", "<u2"),
    ])
    record["normal"] = normals
    record["vertices"] = triangles
    record["attr"] = 0

    with open(path, "wb") as handle:
        handle.write(b"XLab binary STL".ljust(80, b" "))
        handle.write(np.uint32(len(faces)).tobytes())
        handle.write(record.tobytes())


def save_dicom_image(path, array):
    """把二维图像保存为 DICOM 二次采集（Secondary Capture）。"""
    if not PYDICOM_AVAILABLE:
        raise RuntimeError("未安装 pydicom，无法导出 DICOM（pip install pydicom）")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

    data = np.ascontiguousarray(normalize_to_u8(array))
    height, width = data.shape

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    dataset = FileDataset(path, {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = SecondaryCaptureImageStorage
    dataset.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    dataset.PatientName = "XLab^Demo"
    dataset.PatientID = "XLAB"
    dataset.Modality = "OT"
    dataset.SeriesNumber = 1
    dataset.InstanceNumber = 1
    dataset.Rows = height
    dataset.Columns = width
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 8
    dataset.BitsStored = 8
    dataset.HighBit = 7
    dataset.PixelRepresentation = 0
    dataset.PixelData = data.tobytes()
    dataset.save_as(path, write_like_original=False)


def save_nifti_file(path, volume, spacing):
    """把 (z, y, x) 体数据按 NIfTI 约定写回 (x, y, z)。"""
    if not NIBABEL_AVAILABLE:
        raise RuntimeError("未安装 nibabel，无法导出 NIfTI（pip install nibabel）")
    data = np.ascontiguousarray(np.transpose(np.asarray(volume, dtype=np.float32),
                                             (2, 1, 0)))
    affine = np.diag([spacing[2], spacing[1], spacing[0], 1.0])
    image = nib.Nifti1Image(data, affine)
    image.header.set_zooms((float(spacing[2]), float(spacing[1]), float(spacing[0])))
    nib.save(image, path)



def save_array_png(path, array):
    """把浮点数组保存成 8 位灰度 PNG。"""
    data = np.ascontiguousarray(normalize_to_u8(array))
    height, width = data.shape
    image = QImage(data.data, width, height, width,
                   QImage.Format.Format_Grayscale8).copy()
    return bool(image.save(path))



