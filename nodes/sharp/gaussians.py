"""Contains basic data structures and functionality for 3D Gaussians.

For licensing see accompanying LICENSE file.
Copyright (C) 2025 Apple Inc. All Rights Reserved.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np
import torch
from plyfile import PlyData

from . import color_space as cs_utils
from . import linalg
from .covariance_kernel import solve as solve_covariances

LOGGER = logging.getLogger(__name__)


def _ems_spatial_metadata(focal_length_px: float, image_shape: tuple[int, int]) -> dict:
    image_height, image_width = image_shape
    return {
        "format": "ems-spatial",
        "version": 1,
        "animated": False,
        "coordinate_system": "right-handed-y-up-negative-z-forward",
        "width": int(image_width),
        "height": int(image_height),
        "focal_length_px": float(focal_length_px),
    }


def _ems_spatial_comment(focal_length_px: float, image_shape: tuple[int, int]) -> str:
    return "comment EMS_spatial " + json.dumps(
        _ems_spatial_metadata(focal_length_px, image_shape), separators=(",", ":")
    ) + "\n"


BackgroundColor = Literal["black", "white", "random_color", "random_pixel"]


class Gaussians3D(NamedTuple):
    """Represents a collection of 3D Gaussians."""

    mean_vectors: torch.Tensor
    singular_values: torch.Tensor
    quaternions: torch.Tensor
    colors: torch.Tensor
    opacities: torch.Tensor

    def to(self, device: torch.device) -> Gaussians3D:
        """Move Gaussians to device."""
        return Gaussians3D(
            mean_vectors=self.mean_vectors.to(device),
            singular_values=self.singular_values.to(device),
            quaternions=self.quaternions.to(device),
            colors=self.colors.to(device),
            opacities=self.opacities.to(device),
        )


class SceneMetaData(NamedTuple):
    """Meta data about Gaussian scene."""

    focal_length_px: float
    resolution_px: tuple[int, int]
    color_space: cs_utils.ColorSpace


def get_unprojection_matrix(
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    image_shape: tuple[int, int],
) -> torch.Tensor:
    """Compute unprojection matrix to transform Gaussians to Euclidean space.

    Args:
        extrinsics: The 4x4 extrinsics matrix of the camera view.
        intrinsics: The 4x4 intrinsics matrix of the camera view.
        image_shape: The (width, height) of the input image.

    Returns:
        A 4x4 matrix to transform Gaussians from NDC space to Euclidean space.
    """
    device = intrinsics.device
    image_width, image_height = image_shape
    # This matrix converts OpenCV pixel coordinates to NDC coordinates where
    # (-1, 1) denotes the top left and (1, 1) the bottom right of the image.
    #
    # Note that premultiplying the intrinsics with ndc_matrix typically yields a matrix
    # that simply scales the x-axis by 2 * focal_length / image_width and the y-axis by
    # 2 * focal_length / image_height.
    ndc_matrix = torch.tensor(
        [
            [2.0 / image_width, 0.0, -1.0, 0.0],
            [0.0, 2.0 / image_height, -1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        device=device,
    )
    return torch.linalg.inv(ndc_matrix @ intrinsics @ extrinsics)


def unproject_gaussians(
    gaussians_ndc: Gaussians3D,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    image_shape: tuple[int, int],
) -> Gaussians3D:
    """Unproject Gaussians from NDC space to world coordinates."""
    unprojection_matrix = get_unprojection_matrix(extrinsics, intrinsics, image_shape)
    gaussians = apply_transform(gaussians_ndc, unprojection_matrix[:3])
    return gaussians


def apply_transform(gaussians: Gaussians3D, transform: torch.Tensor) -> Gaussians3D:
    """Apply an affine transformation to 3D Gaussians.

    Args:
        gaussians: The Gaussians to transform.
        transform: An affine transform with shape 3x4.

    Returns:
        The transformed Gaussians.

    Note: This operation is not differentiable.
    """
    transform_linear = transform[..., :3, :3]
    transform_offset = transform[..., :3, 3]

    mean_vectors = gaussians.mean_vectors @ transform_linear.T + transform_offset
    # Transform the scaled axes, then form their symmetric Gram matrix. The
    # pointwise operations keep FP32 precision even when another node enables TF32.
    axes = linalg.rotation_matrices_from_quaternions(gaussians.quaternions.float())
    axes = axes * gaussians.singular_values.float().unsqueeze(-2)
    x, y, z = transform_linear.float().unbind(-1)
    transformed_axes = (
        x[..., :, None] * axes[..., 0:1, :]
        + y[..., :, None] * axes[..., 1:2, :]
        + z[..., :, None] * axes[..., 2:3, :]
    )
    covariance_matrices = covariance_from_axes(transformed_axes)
    quaternions, singular_values = decompose_covariance_matrices(covariance_matrices)

    return Gaussians3D(
        mean_vectors=mean_vectors,
        singular_values=singular_values,
        quaternions=quaternions,
        colors=gaussians.colors,
        opacities=gaussians.opacities,
    )


def rotate_gaussians(gaussians: Gaussians3D, rotation: torch.Tensor) -> Gaussians3D:
    """Apply a rigid rotation to the centers and principal axes."""
    quaternions = gaussians.quaternions
    rotation_quaternion = linalg.quaternions_from_rotation_matrices(rotation).to(quaternions)
    real, axis = rotation_quaternion[:1], rotation_quaternion[1:]
    splat_real, splat_axis = quaternions[..., :1], quaternions[..., 1:]
    rotated_real = real * splat_real - (axis * splat_axis).sum(dim=-1, keepdim=True)
    rotated_axis = (
        real * splat_axis
        + axis * splat_real
        + torch.linalg.cross(axis.expand_as(splat_axis), splat_axis)
    )
    return gaussians._replace(
        mean_vectors=gaussians.mean_vectors @ rotation.to(gaussians.mean_vectors).T,
        quaternions=torch.cat((rotated_real, rotated_axis), dim=-1),
    )


def decompose_covariance_matrices(
    covariance_matrices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose 3D covariance matrices into quaternions and singular values.

    Args:
        covariance_matrices: The covariance matrices to decompose.

    Returns:
        Quaternion and singular values corresponding to the orientation and scales of
        the diagonalized matrix.

    Note: This operation is not differentiable.
    """
    device = covariance_matrices.device
    dtype = covariance_matrices.dtype

    # MPS doesn't support linalg.svd — move to CPU for that device only.
    if device.type == "mps":
        covariance_matrices = covariance_matrices.detach().cpu().float()
    else:
        covariance_matrices = covariance_matrices.detach().float()

    rotations, singular_values_2 = solve_covariances(covariance_matrices)

    # Vectorized reflection fix — ensure proper rotations (det > 0)
    dets = torch.linalg.det(rotations)
    mask = dets < 0
    if mask.any():
        rotations[mask, :, -1] *= -1

    quaternions = linalg.quaternions_from_rotation_matrices(rotations)
    quaternions = quaternions.to(dtype=dtype, device=device)
    singular_values = singular_values_2.sqrt().to(dtype=dtype, device=device)
    return quaternions, singular_values


def compose_covariance_matrices(
    quaternions: torch.Tensor, singular_values: torch.Tensor
) -> torch.Tensor:
    """Compose 3D covariance matrices into quaternions and singular values.

    Args:
        quaternions: The quaternions describing the principal basis.
        singular_values: The scales of the diagonalized matrix.

    Returns:
        The 3x3 covariances matrices.
    """
    axes = linalg.rotation_matrices_from_quaternions(quaternions.float())
    return covariance_from_axes(axes * singular_values.float().unsqueeze(-2))


def covariance_from_axes(axes: torch.Tensor) -> torch.Tensor:
    x, y, z = axes.unbind(-1)
    return (
        x[..., :, None] * x[..., None, :]
        + y[..., :, None] * y[..., None, :]
        + z[..., :, None] * z[..., None, :]
    )


def convert_spherical_harmonics_to_rgb(sh0: torch.Tensor) -> torch.Tensor:
    """Convert degree-0 spherical harmonics to RGB.

    Reference:
        https://en.wikipedia.org/wiki/Table_of_spherical_harmonics
    """
    coeff_degree0 = np.sqrt(1.0 / (4.0 * np.pi))
    return sh0 * coeff_degree0 + 0.5


def convert_rgb_to_spherical_harmonics(rgb: torch.Tensor) -> torch.Tensor:
    """Convert RGB to degree-0 spherical harmonics.

    Reference:
        https://en.wikipedia.org/wiki/Table_of_spherical_harmonics
    """
    coeff_degree0 = np.sqrt(1.0 / (4.0 * np.pi))
    return (rgb - 0.5) / coeff_degree0


def load_ply(path: Path) -> tuple[Gaussians3D, SceneMetaData]:
    """Loads a ply from a file."""
    plydata = PlyData.read(path)

    vertices = next(filter(lambda x: x.name == "vertex", plydata.elements))

    properties = ["x", "y", "z"]
    properties.extend([f"f_dc_{i}" for i in range(3)])
    properties.extend([f"scale_{i}" for i in range(3)])
    properties.extend([f"rot_{i}" for i in range(3)])

    for prop in properties:
        if prop not in vertices:
            raise KeyError(f"Incompatible ply file: property {prop} not found in ply elements.")
    mean_vectors = np.stack(
        (
            np.asarray(vertices["x"]),
            np.asarray(vertices["y"]),
            np.asarray(vertices["z"]),
        ),
        axis=1,
    )

    scale_logits = np.stack(
        (
            np.asarray(vertices["scale_0"]),
            np.asarray(vertices["scale_1"]),
            np.asarray(vertices["scale_2"]),
        ),
        axis=1,
    )

    quaternions = np.stack(
        (
            np.asarray(vertices["rot_0"]),
            np.asarray(vertices["rot_1"]),
            np.asarray(vertices["rot_2"]),
            np.asarray(vertices["rot_3"]),
        ),
        axis=1,
    )

    spherical_harmonics_deg0 = np.stack(
        (
            np.asarray(vertices["f_dc_0"]),
            np.asarray(vertices["f_dc_1"]),
            np.asarray(vertices["f_dc_2"]),
        ),
        axis=1,
    )

    colors = convert_spherical_harmonics_to_rgb(spherical_harmonics_deg0)

    opacity_logits = np.asarray(vertices["opacity"])[..., None]

    supplement_elements = [element for element in plydata.elements if element.name != "vertex"]
    supplement_data: dict[str, Any] = {}
    supplement_keys = ["extrinsic", "intrinsic", "color_space", "image_size"]

    for element in supplement_elements:
        for key in supplement_keys:
            if key not in supplement_data and key in element:
                supplement_data[key] = np.asarray(element[key])

    # Parse intrinsics and image_size.
    if "intrinsic" in supplement_data:
        intrinsics_data = supplement_data["intrinsic"]

        # Legacy: image_size is contained in intrinsic element.
        if "image_size" not in supplement_data:
            if len(intrinsics_data) != 4:
                raise ValueError(
                    "Expect legacy intrinsics with len=4 containing image size, "
                    f"but received len={len(intrinsics_data)}"
                )
            focal_length_px = (intrinsics_data[0], intrinsics_data[1])
            width = int(intrinsics_data[2])
            height = int(intrinsics_data[3])

        else:
            if len(intrinsics_data) != 9:
                raise ValueError(
                    "Expect 9 elements in intrinsics, " f"but received {len(intrinsics_data)}."
                )
            intrinsics_matrix = intrinsics_data.reshape((3, 3))
            focal_length_px = (intrinsics_matrix[0, 0], intrinsics_matrix[1, 1])

            image_size_data = supplement_data["image_size"]
            width = image_size_data[0]
            height = image_size_data[1]

    # Default to VGA resolution: focal length = 512, image size = (640, 480).
    else:
        focal_length_px = (512, 512)
        width = 640
        height = 480

    # Parse extrinsics.
    extrinsics_data = supplement_data.get("extrinsic", np.eye(4).flatten())
    extrinsics_matrix = np.eye(4)

    # Legacy: extrinsics store 12 elements.
    if len(extrinsics_data) == 12:
        extrinsics_matrix[:3] = extrinsics_data.reshape((3, 4))
        extrinsics_matrix[:3, :3] = extrinsics_matrix[:3, :3].copy().T
    elif len(extrinsics_data) == 16:
        extrinsics_matrix[:] = extrinsics_data.reshape((4, 4))
    else:
        raise ValueError(f"Unrecognized extrinsics matrix shape {len(extrinsics_data)}")

    # Parse color space.
    color_space_index = supplement_data.get("color_space", 1)
    color_space = cs_utils.decode_color_space(color_space_index)
    colors = torch.from_numpy(colors).view(1, -1, 3).float()

    if color_space == "sRGB":
        # Convert to linearRGB for proper alpha blending.
        colors = cs_utils.sRGB2linearRGB(colors.flatten(0, 1)).view(1, -1, 3)
        color_space = "linearRGB"

    mean_vectors = torch.from_numpy(mean_vectors).view(1, -1, 3).float()
    quaternions = torch.from_numpy(quaternions).view(1, -1, 4).float()
    singular_values = torch.exp(torch.from_numpy(scale_logits).view(1, -1, 3)).float()
    opacities = torch.sigmoid(torch.from_numpy(opacity_logits).view(1, -1)).float()

    gaussians = Gaussians3D(
        mean_vectors=mean_vectors,
        quaternions=quaternions,
        singular_values=singular_values,
        opacities=opacities,
        colors=colors,
    )
    metadata = SceneMetaData(focal_length_px[0], (width, height), color_space)
    return gaussians, metadata


@torch.no_grad()
def save_ply(
    gaussians: Gaussians3D, f_px: float, image_shape: tuple[int, int], path: Path
) -> tuple[None, dict]:
    """Save a predicted Gaussian3D to a ply file.

    Returns:
        tuple: (None, metadata_dict) where metadata_dict contains camera and scene info.
    """

    def _inverse_sigmoid(tensor: torch.Tensor) -> torch.Tensor:
        return torch.log(tensor / (1.0 - tensor))

    xyz = gaussians.mean_vectors.flatten(0, 1)
    scale_logits = torch.log(gaussians.singular_values).flatten(0, 1)
    quaternions = gaussians.quaternions.flatten(0, 1)

    # SHARP takes an image, convert it to sRGB color space as input,
    # and predicts linearRGB Gaussians as output.
    # The SHARP renderer would blend linearRGB Gaussians and convert rendered images and videos
    # back to sRGB for the best display quality.
    #
    # However, public renderers do not have such linear2sRGB conversions after rendering.
    # If they render linearRGB Gaussians as-is, the output would be dark without Gamma correction.
    #
    # To make it compatible to public renderers, we force convert linearRGB to sRGB during export.
    # - The SHARP renderer will still handle conversions properly.
    # - Public renderers will be mostly working fine when regarding sRGB images as linearRGB images,
    #   although for the best performance, it is recommended to apply the conversions.
    colors = convert_rgb_to_spherical_harmonics(
        cs_utils.linearRGB2sRGB(gaussians.colors.flatten(0, 1))
    )
    color_space_index = cs_utils.encode_color_space("sRGB")

    # Store opacity logits.
    opacity_logits = _inverse_sigmoid(gaussians.opacities).flatten(0, 1).unsqueeze(-1)

    attributes = torch.cat(
        (
            xyz,
            colors,
            opacity_logits,
            scale_logits,
            quaternions,
        ),
        dim=1,
    )

    property_names = (
        ["x", "y", "z"]
        + [f"f_dc_{i}" for i in range(3)]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )

    num_gaussians = len(xyz)

    # Write binary PLY directly (bypasses plyfile's slow structured array path)
    header = "ply\nformat binary_little_endian 1.0\n"
    header += _ems_spatial_comment(f_px, image_shape)
    header += f"element vertex {num_gaussians}\n"
    for name in property_names:
        header += f"property float {name}\n"
    header += "end_header\n"

    data = attributes.detach().cpu().to(torch.float32).contiguous().numpy()
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        data.tofile(f)

    # Build metadata dictionary
    image_height, image_width = image_shape

    # Calculate disparity quantiles
    disparity = 1.0 / gaussians.mean_vectors[0, ..., -1]
    quantiles = (
        torch.quantile(disparity, q=torch.tensor([0.1, 0.9], device=disparity.device))
        .float()
        .cpu()
        .numpy()
    )

    # Build intrinsic matrix
    intrinsic = [
        [f_px, 0, image_width * 0.5],
        [0, f_px, image_height * 0.5],
        [0, 0, 1],
    ]

    metadata = {
        "num_gaussians": num_gaussians,
        "image_width": image_width,
        "image_height": image_height,
        "focal_length_px": f_px,
        "intrinsic": intrinsic,
        "extrinsic": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        "disparity_range": [float(quantiles[0]), float(quantiles[1])],
        "color_space": "sRGB",
        "version": [1, 5, 0],
    }

    return None, metadata


def prepare_compressed_ply(gaussians: Gaussians3D) -> tuple[np.ndarray, ...]:
    """Prepare the CPU arrays used by the SuperSplat packer."""
    xyz = gaussians.mean_vectors.flatten(0, 1).detach().cpu().numpy().astype(np.float32)
    scales = torch.log(gaussians.singular_values).flatten(0, 1).detach().cpu().numpy().astype(np.float32)
    rot = gaussians.quaternions.flatten(0, 1).detach().cpu().numpy().astype(np.float32)
    colors_srgb = cs_utils.linearRGB2sRGB(gaussians.colors.flatten(0, 1))
    colors_sh = convert_rgb_to_spherical_harmonics(colors_srgb).detach().cpu().numpy().astype(np.float32)
    opacities_sigmoid = gaussians.opacities.flatten(0, 1).detach().cpu().numpy().astype(np.float32)
    return xyz, scales, rot, colors_sh, opacities_sigmoid


def _packed_header(num_chunks, num_splats, spatial_metadata=None):
    header_core = "ply\nformat binary_little_endian 1.0\ncomment Generated by ComfyUI-Sharp\n"
    if spatial_metadata is not None:
        header_core += _ems_spatial_comment(*spatial_metadata)
    header_core += f"element chunk {num_chunks}\nproperty float min_x\nproperty float min_y\nproperty float min_z\nproperty float max_x\nproperty float max_y\nproperty float max_z\nproperty float min_scale_x\nproperty float min_scale_y\nproperty float min_scale_z\nproperty float max_scale_x\nproperty float max_scale_y\nproperty float max_scale_z\nproperty float min_r\nproperty float min_g\nproperty float min_b\nproperty float max_r\nproperty float max_g\nproperty float max_b\nelement vertex {num_splats}\nproperty uint packed_position\nproperty uint packed_rotation\nproperty uint packed_scale\nproperty uint packed_color\n"
    header_end = "end_header\n"
    # NextPlayer's zero-copy parser creates Float32Array/Uint32Array views over
    # the ranged frame buffer. Keep the binary body naturally aligned for all
    # digit lengths of chunk/splat counts; otherwise the browser must fall back
    # to the generic copying parser for an otherwise identical file.
    required_modulo = (-(len(header_core.encode("ascii")) + len(header_end))) % 4
    if required_modulo:
        padding_chars = (required_modulo - len("comment \n")) % 4
        header_core += f"comment {'p' * padding_chars}\n"
    header = header_core + header_end
    
    return header.encode("utf-8")


def pack_lean32(arrays, spatial_metadata=None):
    from .lean32 import encode
    return encode(arrays, lambda k,n: _packed_header(k,n,spatial_metadata), spatial_metadata is not None)


def pack_compressed_ply(
    arrays: tuple[np.ndarray, ...],
    stable_grid_shape: tuple[int, int] | None = None,
    spatial_metadata: tuple[float, tuple[int, int]] | None = None,
) -> tuple[bytes, int]:
    """Pack prepared arrays into SuperSplat PLY bytes."""
    import io
    SH_C0 = 0.28209479177387814
    xyz, scales, rot, colors_sh, opacities_sigmoid = arrays

    # Compressed PLY stores alpha as UNORM8 and NextPlayer clips packed alpha
    # bytes 0 and 1 (alpha <= 1/255). Decide from the exact integer produced by
    # pack_8_8_8_8 instead of a float threshold: retaining either byte costs
    # file size, upload, sorting and overdraw while producing no pixels.
    packed_alpha = (np.clip(opacities_sigmoid, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    alpha_survives_nextplayer = packed_alpha > 1
    opacities_sigmoid = np.clip(opacities_sigmoid, 1e-7, 1 - 1e-7)
    opacities = np.log(opacities_sigmoid / (1.0 - opacities_sigmoid)).astype(np.float32)

    # 2. Static/independent files omit only values that quantize to exactly zero
    # alpha. Temporal experiments instead retain every finite SHARP grid slot:
    # changing the count by a few thousand invisible splats destroys identity
    # for all ~1.18M slots and forces every animation sample to be a keyframe.
    finite = (np.isfinite(xyz).all(axis=1) & np.isfinite(scales).all(axis=1) &
              np.isfinite(rot).all(axis=1) & np.isfinite(colors_sh).all(axis=1) &
              np.isfinite(opacities))
    if stable_grid_shape is not None:
        if not finite.all():
            invalid = int((~finite).sum())
            raise ValueError(f"Stable temporal layout contains {invalid} non-finite Gaussian slots")
    else:
        mask = finite & alpha_survives_nextplayer
        xyz, scales, rot, colors_sh, opacities = (
            xyz[mask], scales[mask], rot[mask], colors_sh[mask], opacities[mask]
        )
    
    num_splats = len(xyz)
    if num_splats == 0:
        return b"ply\nformat binary_little_endian 1.0\nelement vertex 0\nend_header\n", 0

    # 3. Spatial ordering. Independent files use 3D Morton order. A stable
    # SHARP animation uses fixed 16x16 raster tiles per Gaussian layer, making
    # each 256-splat quantization chunk spatially local without frame-dependent
    # permutations. The order is also directly representable as codec-friendly
    # 2D attribute planes.
    if stable_grid_shape is not None:
        grid_height, grid_width = stable_grid_shape
        pixels = grid_height * grid_width
        if grid_height % 16 or grid_width % 16 or num_splats % pixels:
            raise ValueError(
                f"Stable temporal layout requires 16-aligned grid layers; got "
                f"{grid_width}x{grid_height} for {num_splats} splats"
            )
        layers = num_splats // pixels
        sort_indices = (
            np.arange(num_splats, dtype=np.int64)
            .reshape(layers, grid_height // 16, 16, grid_width // 16, 16)
            .transpose(0, 1, 3, 2, 4)
            .reshape(-1)
        )
    else:
        min_pos, max_pos = xyz.min(axis=0), xyz.max(axis=0)
        extent = max_pos - min_pos
        max_extent = max(extent.max(), 1e-5)
        norm_pos = ((xyz - min_pos) / max_extent * 1023).astype(np.uint32)
        norm_pos = np.clip(norm_pos, 0, 1023)

        def part1by2(n):
            n &= 0x000003ff
            n = (n ^ (n << 16)) & 0xff0000ff
            n = (n ^ (n << 8)) & 0x0300f00f
            n = (n ^ (n << 4)) & 0x030c30c3
            n = (n ^ (n << 2)) & 0x09249249
            return n

        morton_codes = ((part1by2(norm_pos[:, 2]) << 2)
                        + (part1by2(norm_pos[:, 1]) << 1)
                        + part1by2(norm_pos[:, 0]))
        sort_indices = np.argsort(morton_codes)
    xyz, scales, rot, colors_sh, opacities = xyz[sort_indices], scales[sort_indices], rot[sort_indices], colors_sh[sort_indices], opacities[sort_indices]

    # 4. Chunking - pad and reshape for vectorized processing
    chunk_size = 256
    num_chunks = (num_splats + chunk_size - 1) // chunk_size
    pad_size = num_chunks * chunk_size - num_splats
    
    if pad_size > 0:
        xyz = np.pad(xyz, ((0, pad_size), (0, 0)), mode='edge')
        scales = np.pad(scales, ((0, pad_size), (0, 0)), mode='edge')
        rot = np.pad(rot, ((0, pad_size), (0, 0)), mode='edge')
        colors_sh = np.pad(colors_sh, ((0, pad_size), (0, 0)), mode='edge')
        opacities = np.pad(opacities, (0, pad_size), mode='edge')

    xyz_chunks = xyz.reshape(num_chunks, chunk_size, 3)
    scales_chunks = scales.reshape(num_chunks, chunk_size, 3)
    rot_chunks = rot.reshape(num_chunks, chunk_size, 4)
    colors_sh_chunks = colors_sh.reshape(num_chunks, chunk_size, 3)
    opacities_chunks = opacities.reshape(num_chunks, chunk_size)

    # 5. Packing functions
    def pack_11_10_11(x, y, z):
        ix = (x * 2047 + 0.5).astype(np.uint32)
        iy = (y * 1023 + 0.5).astype(np.uint32)
        iz = (z * 2047 + 0.5).astype(np.uint32)
        return (ix << 21) | (iy << 11) | iz

    def pack_8_8_8_8(x, y, z, w):
        ix = (x * 255 + 0.5).astype(np.uint32)
        iy = (y * 255 + 0.5).astype(np.uint32)
        iz = (z * 255 + 0.5).astype(np.uint32)
        iw = (w * 255 + 0.5).astype(np.uint32)
        return (ix << 24) | (iy << 16) | (iz << 8) | iw

    def pack_rot(q):
        q_norm = np.linalg.norm(q, axis=-1, keepdims=True)
        q = q / (q_norm + 1e-8)
        abs_q = np.abs(q)
        largest_idx = np.argmax(abs_q, axis=-1)
        largest_val = q[np.arange(len(q)), largest_idx]
        sign_flip = np.where(largest_val < 0, -1.0, 1.0)[:, None]
        q = q * sign_flip
        
        packed = largest_idx.astype(np.uint32)
        norm_factor = np.sqrt(2) * 0.5
        
        mask = np.ones_like(q, dtype=bool)
        mask[np.arange(len(q)), largest_idx] = False
        others = q[mask].reshape(len(q), 3)
        others = others * norm_factor + 0.5
        others = np.clip(others, 0, 1)
        
        i0 = (others[:, 0] * 1023 + 0.5).astype(np.uint32)
        i1 = (others[:, 1] * 1023 + 0.5).astype(np.uint32)
        i2 = (others[:, 2] * 1023 + 0.5).astype(np.uint32)
        
        packed = (packed << 10) | i0
        packed = (packed << 10) | i1
        packed = (packed << 10) | i2
        return packed

    # 6. Calculate bounds (vectorized across all chunks)
    min_p = xyz_chunks.min(axis=1)
    max_p = xyz_chunks.max(axis=1)
    
    # Clamp scales to [-20, 20]
    scales_chunks = np.clip(scales_chunks, -20, 20)
    min_s = scales_chunks.min(axis=1)
    max_s = scales_chunks.max(axis=1)
    
    # Convert SH to display colors: f_dc * SH_C0 + 0.5
    colors_display = colors_sh_chunks * SH_C0 + 0.5
    min_c = colors_display.min(axis=1)
    max_c = colors_display.max(axis=1)

    # 7. Normalize and pack (vectorized)
    denom_p = max_p - min_p
    denom_p[denom_p < 1e-5] = 1.0
    norm_p = np.clip((xyz_chunks - min_p[:, None, :]) / denom_p[:, None, :], 0, 1)
    packed_pos = pack_11_10_11(norm_p[..., 0], norm_p[..., 1], norm_p[..., 2])
    
    denom_s = max_s - min_s
    denom_s[denom_s < 1e-5] = 1.0
    norm_s = np.clip((scales_chunks - min_s[:, None, :]) / denom_s[:, None, :], 0, 1)
    packed_scale = pack_11_10_11(norm_s[..., 0], norm_s[..., 1], norm_s[..., 2])
    
    denom_c = max_c - min_c
    denom_c[denom_c < 1e-5] = 1.0
    norm_c = np.clip((colors_display - min_c[:, None, :]) / denom_c[:, None, :], 0, 1)
    # Apply sigmoid to opacity logits during packing
    opacity_sigmoid = 1.0 / (1.0 + np.exp(-opacities_chunks))
    packed_color = pack_8_8_8_8(norm_c[..., 0], norm_c[..., 1], norm_c[..., 2], opacity_sigmoid)
    
    packed_rot = pack_rot(rot_chunks.reshape(-1, 4)).reshape(num_chunks, chunk_size)

    # 8. Flatten and trim padding
    packed_pos = packed_pos.flatten()[:num_splats]
    packed_scale = packed_scale.flatten()[:num_splats]
    packed_color = packed_color.flatten()[:num_splats]
    packed_rot = packed_rot.flatten()[:num_splats]

    # 9. Write to buffer
    header = _packed_header(num_chunks, num_splats, spatial_metadata)

    chunk_data = np.stack([
        min_p[..., 0], min_p[..., 1], min_p[..., 2],
        max_p[..., 0], max_p[..., 1], max_p[..., 2],
        min_s[..., 0], min_s[..., 1], min_s[..., 2],
        max_s[..., 0], max_s[..., 1], max_s[..., 2],
        min_c[..., 0], min_c[..., 1], min_c[..., 2],
        max_c[..., 0], max_c[..., 1], max_c[..., 2],
    ], axis=1).astype('<f4')
    
    vertex_data = np.stack([packed_pos, packed_rot, packed_scale, packed_color], axis=1).astype('<u4')
    
    buf = io.BytesIO()
    buf.write(header)
    buf.write(chunk_data.tobytes())
    buf.write(vertex_data.tobytes())
    return buf.getvalue(), num_splats


def compress_gaussians_to_ply_bytes(
    gaussians: Gaussians3D,
    stable_grid_shape: tuple[int, int] | None = None,
    spatial_metadata: tuple[float, tuple[int, int]] | None = None,
) -> tuple[bytes, int]:
    return pack_compressed_ply(prepare_compressed_ply(gaussians), stable_grid_shape, spatial_metadata)


def save_ply_compressed(
    gaussians: Gaussians3D,
    path: Path,
    f_px: float,
    image_shape: tuple[int, int],
    lean32: bool = False,
) -> dict:
    """Save a predicted Gaussian3D to a compressed PLY file (SuperSplat format).
    
    This implementation matches SuperSplat's compressed representation:
    - Splats whose UNORM8 alpha byte is 0 or 1 are omitted losslessly for
      NextPlayer's alpha <= 1/255 renderer contract
    - Colors stored as SH coefficients, converted to display colors per-chunk
    - Morton sorting for spatial coherence
    - 256-splat chunks with per-chunk min/max bounds
    """
    if lean32:
        ply_bytes, num_splats = pack_lean32(prepare_compressed_ply(gaussians), (f_px, image_shape))
    else:
        ply_bytes, num_splats = compress_gaussians_to_ply_bytes(gaussians, spatial_metadata=(f_px, image_shape))
    
    if num_splats == 0:
        LOGGER.warning("No valid splats to save after filtering.")
        return {}
    
    with open(path, 'wb') as f:
        f.write(ply_bytes)

    # Generate metadata
    image_height, image_width = image_shape
    disparity = 1.0 / gaussians.mean_vectors[0, ..., -1]
    quantiles = torch.quantile(disparity, q=torch.tensor([0.1, 0.9], device=disparity.device)).float().cpu().numpy()
    metadata = {
        "num_gaussians": num_splats,
        "image_width": image_width,
        "image_height": image_height,
        "focal_length_px": f_px,
        "intrinsic": [[f_px, 0, image_width * 0.5], [0, f_px, image_height * 0.5], [0, 0, 1]],
        "extrinsic": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        "disparity_range": [float(quantiles[0]), float(quantiles[1])],
        "color_space": "sRGB",
        "version": [1, 5, 0],
    }
    return metadata
