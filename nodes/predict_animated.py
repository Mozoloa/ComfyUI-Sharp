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
        
        Uses the shared compress_gaussians_to_ply_bytes function from gaussians.py.
        """
        from sharp.utils.gaussians import compress_gaussians_to_ply_bytes
        ply_bytes, _ = compress_gaussians_to_ply_bytes(gaussians)
        return ply_bytes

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
