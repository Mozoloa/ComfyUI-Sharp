"""Export SHARP's native two-layer depth prediction for temporal audits.

This node intentionally stops after ``predictor.encode``.  It does not build,
unproject, compress, or save Gaussians, so its output can be compared directly
with a video-depth model without paying for the rest of the SHARP pipeline.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    import folder_paths

    OUTPUT_DIR = folder_paths.get_output_directory()
except ImportError:
    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")


class SharpExportDepthSequence:
    """Export raw SHARP disparity with bounded CPU memory use."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("SHARP_MODEL",),
                "images": ("IMAGE",),
            },
            "optional": {
                "focal_length_px": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 100000.0,
                        "step": 0.1,
                        "tooltip": "Input-image focal length in pixels. Zero uses the fallback FOV.",
                    },
                ),
                "fallback_fov_degrees": (
                    "FLOAT",
                    {
                        "default": 65.0,
                        "min": 1.0,
                        "max": 179.0,
                        "step": 0.1,
                        "tooltip": "Used only when focal_length_px is zero.",
                    },
                ),
                "micro_batch_size": (
                    "INT",
                    {
                        "default": 2,
                        "min": 1,
                        "max": 8,
                        "step": 1,
                        "tooltip": "Frames encoded together. Automatically falls back after a GPU OOM.",
                    },
                ),
                "storage_precision": (["float16", "float32"], {"default": "float16"}),
                "output_prefix": ("STRING", {"default": "sharp_depth_audit"}),
                "profile_stages": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("depth_sequence_path", "depth_preview")
    FUNCTION = "export_depth_sequence"
    CATEGORY = "SHARP/audit"
    OUTPUT_NODE = True
    DESCRIPTION = (
        "Export SHARP's raw two-layer disparity before Gaussian creation. "
        "The saved memory-mapped array is intended for FlashDepth/video-depth comparison."
    )

    @torch.no_grad()
    def export_depth_sequence(
        self,
        model,
        images: torch.Tensor,
        focal_length_px: float = 0.0,
        fallback_fov_degrees: float = 65.0,
        micro_batch_size: int = 2,
        storage_precision: str = "float16",
        output_prefix: str = "sharp_depth_audit",
        profile_stages: bool = True,
    ):
        import comfy.model_management

        if images.dim() == 3:
            images = images.unsqueeze(0)
        if images.dim() != 4 or images.shape[-1] < 3:
            raise ValueError("images must be a ComfyUI IMAGE batch in [N,H,W,C] layout")

        frame_count, input_height, input_width = (int(value) for value in images.shape[:3])
        if frame_count < 1:
            raise ValueError("at least one image is required")

        if focal_length_px > 0:
            resolved_focal_px = float(focal_length_px)
            focal_source = "explicit_px"
        else:
            half_fov = math.radians(float(fallback_fov_degrees)) * 0.5
            resolved_focal_px = (input_width * 0.5) / math.tan(half_fov)
            focal_source = "fallback_fov"
        disparity_factor = resolved_focal_px / input_width

        comfy.model_management.load_models_gpu([model])
        predictor = model.model
        device = model.load_device
        internal_resolution = int(predictor.internal_resolution())
        requested_batch = max(1, min(int(micro_batch_size), frame_count))
        effective_batch = requested_batch
        output_dtype = np.float16 if storage_precision == "float16" else np.float32

        safe_prefix = Path(str(output_prefix)).name.strip() or "sharp_depth_audit"
        timestamp = int(time.time() * 1000)
        export_dir = Path(OUTPUT_DIR) / f"{safe_prefix}_{timestamp}"
        export_dir.mkdir(parents=True, exist_ok=False)
        disparity_path = export_dir / "disparity.npy"
        manifest_path = export_dir / "manifest.json"

        disparity_memmap = None
        previews = []
        frame_index = 0
        encode_seconds = 0.0
        preprocess_seconds = 0.0
        export_start = time.perf_counter()

        while frame_index < frame_count:
            chunk_count = min(effective_batch, frame_count - frame_index)
            try:
                preprocess_start = time.perf_counter()
                image_batch = (
                    images[frame_index:frame_index + chunk_count, ..., :3]
                    .permute(0, 3, 1, 2)
                    .contiguous()
                    .to(device=device, dtype=torch.float32)
                )
                image_batch = F.interpolate(
                    image_batch,
                    size=(internal_resolution, internal_resolution),
                    mode="bilinear",
                    align_corners=True,
                )
                preprocess_seconds += time.perf_counter() - preprocess_start

                start_event = end_event = None
                if profile_stages and device.type == "cuda":
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record()
                encode_start = time.perf_counter()
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=device.type == "cuda",
                ):
                    monodepth_output, _ = predictor.encode(image_batch)
                if end_event is not None:
                    end_event.record()
                    end_event.synchronize()
                    encode_seconds += start_event.elapsed_time(end_event) / 1000.0
                else:
                    encode_seconds += time.perf_counter() - encode_start

                disparity = monodepth_output.disparity.detach().float().cpu()
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or chunk_count <= 1:
                    raise
                effective_batch = max(1, chunk_count // 2)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue

            if disparity_memmap is None:
                layer_count = int(disparity.shape[1])
                depth_height = int(disparity.shape[2])
                depth_width = int(disparity.shape[3])
                disparity_memmap = np.lib.format.open_memmap(
                    disparity_path,
                    mode="w+",
                    dtype=output_dtype,
                    shape=(frame_count, layer_count, depth_height, depth_width),
                )

            disparity_np = disparity.numpy()
            disparity_memmap[frame_index:frame_index + chunk_count] = disparity_np.astype(
                output_dtype, copy=False
            )

            # A small per-frame preview is enough to spot temporal instability,
            # while the unnormalized numeric data remains in disparity.npy.
            preview = F.interpolate(
                disparity[:, :1],
                size=(384, 384),
                mode="bilinear",
                align_corners=False,
            )[:, 0]
            for frame in preview:
                low = torch.quantile(frame, 0.01)
                high = torch.quantile(frame, 0.99)
                normalized = ((frame - low) / (high - low).clamp_min(1e-6)).clamp(0.0, 1.0)
                previews.append(normalized.unsqueeze(-1).repeat(1, 1, 3))

            frame_index += chunk_count
            del image_batch, monodepth_output, disparity, disparity_np

        disparity_memmap.flush()
        total_seconds = time.perf_counter() - export_start
        manifest = {
            "format": "ngty-sharp-depth-sequence",
            "version": 1,
            "frame_count": frame_count,
            "layer_count": int(disparity_memmap.shape[1]),
            "depth_width": int(disparity_memmap.shape[3]),
            "depth_height": int(disparity_memmap.shape[2]),
            "input_width": input_width,
            "input_height": input_height,
            "focal_length_px": resolved_focal_px,
            "focal_source": focal_source,
            "disparity_factor": disparity_factor,
            "depth_formula": "depth_m_like = disparity_factor / disparity",
            "storage_dtype": np.dtype(output_dtype).name,
            "disparity_file": disparity_path.name,
            "requested_micro_batch_size": requested_batch,
            "effective_micro_batch_size": effective_batch,
            "profile": {
                "preprocess_seconds": preprocess_seconds,
                "sharp_encode_seconds": encode_seconds,
                "total_seconds": total_seconds,
                "seconds_per_frame": total_seconds / frame_count,
            },
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return (str(export_dir), torch.stack(previews, dim=0))


NODE_CLASS_MAPPINGS = {
    "SharpExportDepthSequence": SharpExportDepthSequence,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SharpExportDepthSequence": "SHARP Export Depth Sequence (Audit)",
}
