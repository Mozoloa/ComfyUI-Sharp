"""SharpPredictAnimated node for ComfyUI-Sharp - Generate animated splats from video frames."""

import io
import json
import os
import struct
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


def log(msg: str):
    """Log to stderr so it shows in ComfyUI console."""
    print(f"[SHARP] {msg}", file=sys.stderr, flush=True)

# Try to import ComfyUI folder_paths for output directory
try:
    import folder_paths
    OUTPUT_DIR = folder_paths.get_output_directory()
except ImportError:
    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")

from ..utils.image import comfy_to_numpy_rgb, convert_focallength


# File format constants
SPLATSEQ_MAGIC = b'SPLATSEQ'
SPLATSEQ_VERSION = 1


class SharpPredictAnimated:
    """Generate animated 3D Gaussian Splat sequence from video frames."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("SHARP_MODEL",),
                "images": ("IMAGE",),
            },
            "optional": {
                "mask": ("MASK",),
                "fps": ("FLOAT", {
                    "default": 24.0,
                    "min": 1.0,
                    "max": 120.0,
                    "step": 1.0,
                    "tooltip": "Frames per second for playback."
                }),
                "focal_length_mm": ("FLOAT", {
                    "default": 30.0,
                    "min": 0.0,
                    "max": 500.0,
                    "step": 0.1,
                    "tooltip": "Focal length in mm (35mm equivalent). 0 = auto."
                }),
                "lock_camera": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Use first frame's camera params for all frames (reduces jitter)."
                }),
                "output_prefix": ("STRING", {
                    "default": "animated",
                    "tooltip": "Prefix for output filename."
                }),
                "compress": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Use compressed PLY format (16x smaller, lossy)."
                }),
                "mask_threshold": ("FLOAT", {
                    "default": 0.05,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "tooltip": "Splats with mask value below this are deleted. Higher = more aggressive removal."
                }),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("splatseq_path",)
    FUNCTION = "predict_animated"
    CATEGORY = "SHARP"
    OUTPUT_NODE = True
    DESCRIPTION = "Generate animated 3D Gaussian Splat sequence (.splatseq) from video frames. Output is a single file containing all frames for playback."

    @torch.no_grad()
    def predict_animated(
        self,
        model: dict,
        images: torch.Tensor,
        mask: torch.Tensor = None,
        fps: float = 24.0,
        focal_length_mm: float = 30.0,
        lock_camera: bool = True,
        output_prefix: str = "animated",
        compress: bool = True,
        mask_threshold: float = 0.05,
    ):
        """Process video frames and create animated splat sequence."""
        from sharp.utils.gaussians import save_ply, save_ply_compressed, unproject_gaussians, Gaussians3D

        predictor = model["predictor"]
        device = torch.device(model["device"])
        internal_shape = (1536, 1536)

        # Handle batch dimension
        if images.dim() == 3:
            images = images.unsqueeze(0)
        
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)

        batch_size = images.shape[0]
        log(f"Processing {batch_size} frames at {fps} fps, compress={compress}")
        if mask is not None:
            log(f"Mask: {mask.shape[0]} frames")

        if batch_size < 2:
            raise ValueError("Animated splat requires at least 2 frames. Use SharpPredict for single images.")

        # Ensure output directory exists
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        timestamp = int(time.time() * 1000)
        output_filename = f"{output_prefix}_{timestamp}.splatseq"
        output_path = os.path.join(OUTPUT_DIR, output_filename)

        # Storage for all frames
        frame_data_list = []
        locked_intrinsics = None
        locked_f_px = None

        inference_start = time.time()

        for i in range(batch_size):
            frame_start = time.time()
            
            # Extract single frame
            single_image = images[i:i+1]
            
            # Handle RGBA input - extract alpha as mask if no explicit mask
            single_mask = None
            if single_image.shape[-1] == 4:
                extracted_alpha = single_image[..., 3]
                if mask is None:
                    single_mask = extracted_alpha[0]  # [H, W]
                single_image = single_image[..., :3]
            
            # Get explicit mask for this frame
            if mask is not None:
                mask_idx = i if i < mask.shape[0] else mask.shape[0] - 1
                single_mask = mask[mask_idx]
            
            image_np = comfy_to_numpy_rgb(single_image)
            height, width = image_np.shape[:2]

            # Determine focal length
            if focal_length_mm > 0:
                f_px = convert_focallength(width, height, focal_length_mm)
            else:
                f_px = convert_focallength(width, height, 30.0)

            # Lock camera to first frame if enabled
            if lock_camera and locked_f_px is not None:
                f_px = locked_f_px

            if i == 0:
                log(f"Frame size: {width}x{height}, focal: {f_px:.1f}px")
                locked_f_px = f_px

            # Run inference
            gaussians, intrinsics = self._predict_frame(
                predictor, image_np, f_px, device, internal_shape, height, width
            )

            # Lock intrinsics from first frame
            if lock_camera and locked_intrinsics is not None:
                intrinsics = locked_intrinsics
            elif i == 0:
                locked_intrinsics = intrinsics

            # Apply mask if provided (filter out background splats)
            if single_mask is not None:
                gaussians = self._apply_mask(gaussians, single_mask, predictor.output_resolution, device, mask_threshold)

            # Serialize frame to PLY bytes
            num_gaussians = gaussians.mean_vectors.shape[1]
            ply_bytes = self._gaussians_to_ply_bytes(gaussians, f_px, (height, width), compress)
            frame_data_list.append(ply_bytes)

            frame_time = time.time() - frame_start
            log(f"Frame {i+1}/{batch_size} - {num_gaussians:,} splats ({frame_time:.2f}s)")

        inference_time = time.time() - inference_start
        log(f"Total inference: {inference_time:.2f}s ({inference_time/batch_size:.2f}s/frame)")

        # Build and save .splatseq file
        self._save_splatseq(
            output_path,
            frame_data_list,
            fps=fps,
            width=width,
            height=height,
            focal_length_px=locked_f_px,
            compress=compress
        )

        total_size = os.path.getsize(output_path)
        log(f"Saved: {output_path}")
        log(f"Total size: {total_size / (1024*1024):.2f} MB ({total_size / batch_size / 1024:.1f} KB/frame)")

        return (output_path,)

    def _predict_frame(
        self,
        predictor,
        image: np.ndarray,
        f_px: float,
        device: torch.device,
        internal_shape: tuple,
        height: int,
        width: int,
    ):
        """Run inference on a single frame."""
        from sharp.utils.gaussians import unproject_gaussians

        # Convert to tensor and normalize
        image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0

        # Resize to internal resolution
        image_resized_pt = F.interpolate(
            image_pt[None],
            size=(internal_shape[1], internal_shape[0]),
            mode="bilinear",
            align_corners=True,
        )

        # Encode with autocast for faster inference
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            monodepth_output, _ = predictor.encode(image_resized_pt)

        # Decode with focal length
        disparity_factor = torch.tensor([f_px / width]).float().to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            gaussians_ndc = predictor.decode(monodepth_output, image_resized_pt, disparity_factor)

        # Build intrinsics
        intrinsics = (
            torch.tensor(
                [
                    [f_px, 0, width / 2, 0],
                    [0, f_px, height / 2, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                ]
            )
            .float()
            .to(device)
        )
        intrinsics_resized = intrinsics.clone()
        intrinsics_resized[0] *= internal_shape[0] / width
        intrinsics_resized[1] *= internal_shape[1] / height

        # Unproject to world coordinates
        gaussians = unproject_gaussians(
            gaussians_ndc, torch.eye(4).to(device), intrinsics_resized, internal_shape
        )

        return gaussians, intrinsics

    def _apply_mask(
        self,
        gaussians,
        mask: torch.Tensor,
        output_resolution: int,
        device: torch.device,
        mask_threshold: float = 0.05,
    ):
        """Apply mask to filter out background gaussians with smooth opacity falloff."""
        from sharp.utils.gaussians import Gaussians3D

        # Resize mask to output resolution with bilinear for smooth edges
        mask_tensor = mask.float().to(device)
        if mask_tensor.dim() == 2:
            mask_tensor = mask_tensor[None, None, ...]
        elif mask_tensor.dim() == 3:
            mask_tensor = mask_tensor[:, None, ...]
        
        mask_resized = F.interpolate(
            mask_tensor,
            size=(output_resolution, output_resolution),
            mode="bilinear",
            align_corners=False,
        )
        mask_flat = mask_resized.flatten()

        # Determine number of layers
        num_gaussians = gaussians.mean_vectors.shape[1]
        num_pixels = mask_flat.shape[0]
        num_layers = num_gaussians // num_pixels

        # Repeat mask for all layers
        mask_final = mask_flat.repeat(num_layers)

        # Filter out splats below threshold (removes invisible bloat)
        keep_indices = mask_final >= mask_threshold

        # Remap mask values from [threshold, 1] to [0, 1] for smooth falloff
        # This ensures splats at the threshold edge start at 0 opacity
        mask_remapped = (mask_final - mask_threshold) / (1.0 - mask_threshold + 1e-6)
        mask_remapped = mask_remapped.clamp(0.0, 1.0)

        # Modulate opacity by remapped mask value
        modulated_opacities = gaussians.opacities.squeeze(0) * mask_remapped

        return Gaussians3D(
            mean_vectors=gaussians.mean_vectors[:, keep_indices, :],
            singular_values=gaussians.singular_values[:, keep_indices, :],
            quaternions=gaussians.quaternions[:, keep_indices, :],
            colors=gaussians.colors[:, keep_indices, :],
            opacities=modulated_opacities[keep_indices].unsqueeze(0),
        )

    def _gaussians_to_ply_bytes(
        self,
        gaussians,
        f_px: float,
        image_shape: tuple,
        compress: bool = False
    ) -> bytes:
        """Serialize Gaussians to PLY format in memory."""
        from sharp.utils import color_space as cs_utils
        from plyfile import PlyData, PlyElement

        num_gaussians = gaussians.mean_vectors.shape[1]
        
        if compress:
            return self._gaussians_to_compressed_ply_bytes(gaussians, f_px, image_shape)
        else:
            pass  # Uncompressed path

        def _inverse_sigmoid(tensor: torch.Tensor) -> torch.Tensor:
            return torch.log(tensor / (1.0 - tensor))

        height, width = image_shape

        xyz = gaussians.mean_vectors.flatten(0, 1).cpu().numpy()
        scale_logits = torch.log(gaussians.singular_values).flatten(0, 1).cpu().numpy()
        quaternions = gaussians.quaternions.flatten(0, 1).cpu().numpy()
        
        # Convert colors
        from sharp.utils.gaussians import convert_rgb_to_spherical_harmonics
        colors = convert_rgb_to_spherical_harmonics(
            cs_utils.linearRGB2sRGB(gaussians.colors.flatten(0, 1))
        ).cpu().numpy()
        
        opacity_logits = _inverse_sigmoid(gaussians.opacities).flatten(0, 1).unsqueeze(-1).cpu().numpy()

        # Build structured array
        dtype_full = [
            (attr, 'f4')
            for attr in ['x', 'y', 'z']
            + [f'f_dc_{i}' for i in range(3)]
            + ['opacity']
            + [f'scale_{i}' for i in range(3)]
            + [f'rot_{i}' for i in range(4)]
        ]

        attributes = np.concatenate([xyz, colors, opacity_logits, scale_logits, quaternions], axis=1)
        elements = np.empty(len(attributes), dtype=dtype_full)
        elements[:] = list(map(tuple, attributes))

        vertex_element = PlyElement.describe(elements, 'vertex')
        ply_data = PlyData([vertex_element])

        # Write to bytes
        buffer = io.BytesIO()
        ply_data.write(buffer)
        return buffer.getvalue()

    def _gaussians_to_compressed_ply_bytes(
        self,
        gaussians,
        f_px: float,
        image_shape: tuple,
    ) -> bytes:
        """Serialize Gaussians to compressed PLY format (SuperSplat) in memory.
        
        This reduces file size by ~16x compared to standard PLY format.
        """
        from sharp.utils import color_space as cs_utils

        # 1. Prepare Data
        xyz = gaussians.mean_vectors.flatten(0, 1).detach().cpu().numpy()
        scales = torch.log(gaussians.singular_values).flatten(0, 1).detach().cpu().numpy()
        rot = gaussians.quaternions.flatten(0, 1).detach().cpu().numpy()
        colors_linear = gaussians.colors.flatten(0, 1)
        colors_srgb = cs_utils.linearRGB2sRGB(colors_linear).detach().cpu().numpy()
        opacities = torch.sigmoid(gaussians.opacities).flatten(0, 1).detach().cpu().numpy()

        # 2. Filter invalid values
        min_opacity = 1.0 / 255.0
        mask = (opacities > min_opacity) & \
               np.isfinite(xyz).all(axis=1) & \
               np.isfinite(scales).all(axis=1) & \
               np.isfinite(rot).all(axis=1) & \
               np.isfinite(colors_srgb).all(axis=1)
        
        xyz = xyz[mask]
        scales = scales[mask]
        rot = rot[mask]
        colors_srgb = colors_srgb[mask]
        opacities = opacities[mask]
        
        num_splats = len(xyz)
        if num_splats == 0:
            # Return minimal valid PLY
            return b"ply\nformat binary_little_endian 1.0\nelement vertex 0\nend_header\n"

        # 3. Morton Sort for better compression
        min_pos = xyz.min(axis=0)
        max_pos = xyz.max(axis=0)
        extent = max_pos - min_pos
        max_extent = max(extent.max(), 1e-5)
        
        norm_pos = ((xyz - min_pos) / max_extent * 1023).astype(np.uint32)
        norm_pos = np.clip(norm_pos, 0, 1023)
        
        def part1by2(n):
            n &= 0x000003ff
            n = (n ^ (n << 16)) & 0xff0000ff
            n = (n ^ (n <<  8)) & 0x0300f00f
            n = (n ^ (n <<  4)) & 0x030c30c3
            n = (n ^ (n <<  2)) & 0x09249249
            return n
        
        morton_codes = (part1by2(norm_pos[:, 2]) << 2) + \
                       (part1by2(norm_pos[:, 1]) << 1) + \
                       part1by2(norm_pos[:, 0])
        
        sort_indices = np.argsort(morton_codes)
        
        xyz = xyz[sort_indices]
        scales = scales[sort_indices]
        rot = rot[sort_indices]
        colors_srgb = colors_srgb[sort_indices]
        opacities = opacities[sort_indices]

        # 4. Chunking
        chunk_size = 256
        num_chunks = (num_splats + chunk_size - 1) // chunk_size
        
        pad_size = num_chunks * chunk_size - num_splats
        if pad_size > 0:
            xyz = np.pad(xyz, ((0, pad_size), (0, 0)), mode='edge')
            scales = np.pad(scales, ((0, pad_size), (0, 0)), mode='edge')
            rot = np.pad(rot, ((0, pad_size), (0, 0)), mode='edge')
            colors_srgb = np.pad(colors_srgb, ((0, pad_size), (0, 0)), mode='edge')
            opacities = np.pad(opacities, (0, pad_size), mode='edge')

        xyz_chunks = xyz.reshape(num_chunks, chunk_size, 3)
        scales_chunks = scales.reshape(num_chunks, chunk_size, 3)
        rot_chunks = rot.reshape(num_chunks, chunk_size, 4)
        colors_chunks = colors_srgb.reshape(num_chunks, chunk_size, 3)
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

        # Bounds
        min_p = xyz_chunks.min(axis=1)
        max_p = xyz_chunks.max(axis=1)
        
        min_s = np.clip(scales_chunks.min(axis=1), -20, 20)
        max_s = np.clip(scales_chunks.max(axis=1), -20, 20)
        scales_chunks = np.clip(scales_chunks, -20, 20)
        
        min_c = colors_chunks.min(axis=1)
        max_c = colors_chunks.max(axis=1)
        
        # Normalize and Pack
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
        norm_c = np.clip((colors_chunks - min_c[:, None, :]) / denom_c[:, None, :], 0, 1)
        packed_color = pack_8_8_8_8(norm_c[..., 0], norm_c[..., 1], norm_c[..., 2], opacities_chunks)
        
        packed_rot = pack_rot(rot_chunks.reshape(-1, 4)).reshape(num_chunks, chunk_size)
        
        # Flatten (trim padding)
        packed_pos = packed_pos.flatten()[:num_splats]
        packed_scale = packed_scale.flatten()[:num_splats]
        packed_color = packed_color.flatten()[:num_splats]
        packed_rot = packed_rot.flatten()[:num_splats]
        
        # 6. Write to buffer
        header = f"""ply
format binary_little_endian 1.0
comment Generated by ComfyUI-Sharp (animated)
element chunk {num_chunks}
property float min_x
property float min_y
property float min_z
property float max_x
property float max_y
property float max_z
property float min_scale_x
property float min_scale_y
property float min_scale_z
property float max_scale_x
property float max_scale_y
property float max_scale_z
property float min_r
property float min_g
property float min_b
property float max_r
property float max_g
property float max_b
element vertex {num_splats}
property uint packed_position
property uint packed_rotation
property uint packed_scale
property uint packed_color
end_header
"""
        
        buffer = io.BytesIO()
        buffer.write(header.encode('utf-8'))
        
        chunk_data = np.stack([
            min_p[..., 0], min_p[..., 1], min_p[..., 2],
            max_p[..., 0], max_p[..., 1], max_p[..., 2],
            min_s[..., 0], min_s[..., 1], min_s[..., 2],
            max_s[..., 0], max_s[..., 1], max_s[..., 2],
            min_c[..., 0], min_c[..., 1], min_c[..., 2],
            max_c[..., 0], max_c[..., 1], max_c[..., 2],
        ], axis=1).astype('<f4')
        buffer.write(chunk_data.tobytes())
        
        vertex_data = np.stack([
            packed_pos,
            packed_rot,
            packed_scale,
            packed_color
        ], axis=1).astype('<u4')
        buffer.write(vertex_data.tobytes())
        
        return buffer.getvalue()

    def _save_splatseq(
        self,
        output_path: str,
        frame_data_list: list,
        fps: float,
        width: int,
        height: int,
        focal_length_px: float,
        compress: bool
    ):
        """Save all frames to a .splatseq file.
        
        Format:
        - ZIP file containing:
          - manifest.json (metadata)
          - frames/000.ply, frames/001.ply, ... (individual PLY files)
        """
        ext = ".compressed.ply" if compress else ".ply"
        manifest = {
            "format": "splatseq",
            "version": SPLATSEQ_VERSION,
            "fps": fps,
            "frame_count": len(frame_data_list),
            "width": width,
            "height": height,
            "focal_length_px": focal_length_px,
            "compressed": compress,
            "frames": [f"frames/{i:04d}{ext}" for i in range(len(frame_data_list))]
        }

        # Use STORED (no compression) for browser compatibility
        # Browser DecompressionStream has issues with ZIP's deflate format
        with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_STORED) as zf:
            # Write manifest
            zf.writestr("manifest.json", json.dumps(manifest, indent=2))
            
            # Write frames
            for i, frame_bytes in enumerate(frame_data_list):
                zf.writestr(f"frames/{i:04d}{ext}", frame_bytes)


NODE_CLASS_MAPPINGS = {
    "SharpPredictAnimated": SharpPredictAnimated,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SharpPredictAnimated": "SHARP Predict Animated (Video to Splat Sequence)",
}
