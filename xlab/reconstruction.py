# -*- coding: utf-8 -*-
"""Marching Cubes 三维重建。"""
import numpy as np

from .deps import SCIPY_AVAILABLE, ndi, SKIMAGE_AVAILABLE, skmeasure
from .accel import accelerator


# ============================ 三维重建与几何导出 ============================
def _block_max_pool(mask, step):
    """按 step 做块内最大池化，降采样时保留薄骨壳。"""
    mask = np.asarray(mask, dtype=bool)
    nz, ny, nx = mask.shape
    pad = ((-nz) % step, (-ny) % step, (-nx) % step)
    if any(pad):
        mask = np.pad(mask, ((0, pad[0]), (0, pad[1]), (0, pad[2])),
                      mode="constant", constant_values=False)
    nz, ny, nx = mask.shape
    blocks = mask.reshape(nz // step, step, ny // step, step, nx // step, step)
    return blocks.any(axis=(1, 3, 5))


def _marching_cubes_mesh_python(volume, spacing, iso, max_dim=128, smooth=False,
                                solidify=True):
    """对 HU 体数据提取等值面。

    降采样时使用块内最大池化而不是抽样，保证 1-2 体素厚的骨壳不会被打断。
    smooth=True 时先轻微膨胀闭合薄壳；solidify=True 会填充封闭空腔（颅骨等
    薄壳结构），再用高斯场提取单层外表面，避免内/外表面交错产生条纹。
    """
    if not SKIMAGE_AVAILABLE:
        raise RuntimeError("三维重建需要 scikit-image（pip install scikit-image）")
    vol = np.asarray(volume, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError("三维重建需要三维体数据")

    step = max(1, int(np.ceil(max(vol.shape) / float(max_dim))))
    mask = vol >= float(iso)
    used_spacing = tuple(float(s) * step for s in spacing)
    if step > 1:
        mask = _block_max_pool(mask, step)

    if not mask.any():
        raise RuntimeError("当前阈值下没有可重建的体素，请降低骨阈值")

    if smooth and SCIPY_AVAILABLE:
        # 先轻微膨胀让 1-2 体素厚的骨壳闭合
        mask = ndi.binary_dilation(mask, iterations=1)
        if solidify:
            # 颅骨等闭合薄壳：先闭运算补住体素级缺口，再填内部空腔，
            # 最后做高斯平滑，只保留连续的外表面
            structure = ndi.generate_binary_structure(3, 3)
            mask = ndi.binary_closing(mask, structure, iterations=2)
            filled = ndi.binary_fill_holes(mask)
            if filled.sum() > 1.4 * max(int(mask.sum()), 1):
                field = ndi.gaussian_filter(filled.astype(np.float32), sigma=2.2)
                verts, faces, _, _ = skmeasure.marching_cubes(
                    field, level=0.5, spacing=used_spacing
                )
            else:
                inside = ndi.distance_transform_edt(mask)
                outside = ndi.distance_transform_edt(~mask)
                field = ndi.gaussian_filter(
                    (inside - outside).astype(np.float32), sigma=1.0)
                verts, faces, _, _ = skmeasure.marching_cubes(
                    field, level=0.0, spacing=used_spacing
                )
        else:
            # 不填充空腔时用有符号距离场，保留内表面和骨壳厚度
            inside = ndi.distance_transform_edt(mask)
            outside = ndi.distance_transform_edt(~mask)
            field = ndi.gaussian_filter((inside - outside).astype(np.float32),
                                        sigma=1.0)
            verts, faces, _, _ = skmeasure.marching_cubes(
                field, level=0.0, spacing=used_spacing
            )
    else:
        verts, faces, _, _ = skmeasure.marching_cubes(
            mask.astype(np.float32), level=0.5, spacing=used_spacing
        )
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)

    # 去掉退化三角形（重合顶点/零面积），否则法线计算会出现局部“麻点”
    valid = ((faces[:, 0] != faces[:, 1])
             & (faces[:, 1] != faces[:, 2])
             & (faces[:, 0] != faces[:, 2]))
    faces = faces[valid]
    triangles = verts[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1)
    faces = faces[areas > 1e-9]
    if len(faces) == 0:
        raise RuntimeError("等值面提取失败，请调整阈值后重试")

    # 统一为外向法线（逆时针绕序），渲染时才能做背面剔除
    triangles = verts[faces]
    signed_volume = np.einsum(
        "ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])
    ).sum()
    if signed_volume < 0:
        faces = faces[:, [0, 2, 1]]

    triangles = verts[faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0],
                            triangles[:, 2] - triangles[:, 0])
    normals = np.zeros_like(verts)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths == 0] = 1.0
    normals /= lengths[:, None]
    return verts, faces, normals.astype(np.float32)



def marching_cubes_mesh(volume, spacing, iso, max_dim=128, smooth=False,
                        solidify=True, use_native=True):
    """Marching Cubes 统一入口；可替换为 C++ 原生加速实现。"""
    native = accelerator.get("marching_cubes_mesh") if use_native else None
    if native is not None:
        return native(volume, spacing, iso, max_dim=max_dim,
                      smooth=smooth, solidify=solidify)
    return _marching_cubes_mesh_python(
        volume, spacing, iso, max_dim=max_dim,
        smooth=smooth, solidify=solidify,
    )


