"""SharpPredictAnimated node for ComfyUI-Sharp - Generate animated splats from video frames."""

import io
import json
import os
import struct
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .predict import resize_visible_depth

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

from .utils.image import comfy_to_numpy_rgb, convert_focallength
from .sharp.gaussians import pack_compressed_ply, prepare_compressed_ply, rotate_gaussians


# File format constants
SPLATSEQ_MAGIC = b'SPLATSEQ'
SPLATSEQ_VERSION = 1
SPLATSTREAM_MAGIC = b'EMSSPLAT'
SPLATSTREAM_VERSION = 1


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
                "audio_offset_seconds": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 86400.0,
                    "step": 0.001,
                    "tooltip": "Start time in the source video's audio track for trimmed animated splats."
                }),
                "focal_length_mm": ("FLOAT", {
                    "default": 30.0,
                    "min": 0.0,
                    "max": 500.0,
                    "step": 0.1,
                    "tooltip": "Focal length in mm (35mm equivalent). 0 = auto. Ignored if focal_length_px or fov_degrees provided."
                }),
                "fov_degrees": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 180.0,
                    "step": 0.1,
                    "tooltip": "Horizontal FOV in degrees (e.g. from FOV Estimator node). Overrides focal_length_mm. 0 = disabled."
                }),
                "lock_camera": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Use first frame's camera params for all frames (reduces jitter)."
                }),
                "stabilize_depth": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Normalize depth scale across frames to reduce breathing/jitter artifacts."
                }),
                "output_prefix": ("STRING", {
                    "default": "animated",
                    "tooltip": "Prefix for output filename."
                }),
                "compress": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Use compressed PLY format (16x smaller, lossy)."
                }),
                "lean32": ("BOOLEAN", {"default": False}),
                "mask_threshold": ("FLOAT", {
                    "default": 0.01,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "tooltip": "Alpha noise floor. Retained matte values are preserved without contrast remapping."
                }),
                "focal_length_px": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 100000.0,
                    "step": 0.1,
                    "tooltip": "Focal length in pixels (e.g. from GeoCalib node). Overrides fov_degrees and focal_length_mm. 0 = disabled."
                }),
                "fix_orientation": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Convert SHARP's OpenCV-style axes into the viewer axes. Makes the model upright and in front in both desktop and VR."
                }),
                "temporal_layout": (["independent_morton", "stable_grid"], {
                    "default": "independent_morton",
                    "tooltip": "Experimental stable_grid keeps fixed SHARP slots and 16x16 raster tiles so temporal/GOP codecs can exploit correspondence."
                }),
                "temporal_geometry": (["off", "ema_feature_stats"], {
                    "default": "off",
                    "tooltip": "Experimental SHARP-native stabilization. Keeps the internal geometry signal's per-channel level and contrast steady over time. It does not blend pixels, colors, alpha, or finished splats."
                }),
                "geometry_ema_alpha": ("FLOAT", {
                    "default": 0.10,
                    "min": 0.01,
                    "max": 1.0,
                    "step": 0.01,
                    "tooltip": "How quickly geometry statistics follow the current frame. 0.10 is steadier; 1.0 is equivalent to no stabilization."
                }),
                "temporal_depth": (["off", "ema_decoder_stats"], {
                    "default": "off",
                    "tooltip": "Experimental depth stabilization before splat creation. Keeps SHARP's depth-decoder feature levels steady without averaging pixels or replacing SHARP depth."
                }),
                "depth_ema_alpha": ("FLOAT", {
                    "default": 0.10,
                    "min": 0.01,
                    "max": 1.0,
                    "step": 0.01,
                    "tooltip": "How quickly depth-decoder statistics follow the current frame. 0.10 is steadier; 1.0 is equivalent to no stabilization."
                }),
                "micro_batch_size": ("INT", {
                    "default": 2,
                    "min": 1,
                    "max": 8,
                    "step": 1,
                    "tooltip": "Frames processed together by SHARP. Automatically falls back to a smaller batch on GPU out-of-memory."
                }),
                "visible_depth": ("EMS_METRIC_DEPTH",),
                "profile_stages": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Measure SHARP encode/decode/unprojection and CPU serialization time. Adds one GPU synchronization per micro-batch."
                }),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("splatseq_path",)
    FUNCTION = "predict_animated"
    CATEGORY = "SHARP"
    OUTPUT_NODE = True
    DESCRIPTION = "Generate an indexed .splatstream animation for bounded-memory HTTP range playback and audio synchronization."

    @torch.no_grad()
    def predict_animated(
        self,
        model: dict,
        images: torch.Tensor,
        mask: torch.Tensor = None,
        fps: float = 24.0,
        audio_offset_seconds: float = 0.0,
        focal_length_mm: float = 30.0,
        focal_length_px: float = 0.0,
        fov_degrees: float = 0.0,
        lock_camera: bool = True,
        stabilize_depth: bool = True,
        output_prefix: str = "animated",
        compress: bool = True,
        mask_threshold: float = 0.01,
        fix_orientation: bool = True,
        temporal_layout: str = "independent_morton",
        temporal_geometry: str = "off",
        geometry_ema_alpha: float = 0.10,
        temporal_depth: str = "off",
        depth_ema_alpha: float = 0.10,
        micro_batch_size: int = 2,
        profile_stages: bool = False,
        visible_depth: torch.Tensor | None = None,
        lean32: bool = False,
    ):
        """Process video frames and create animated splat sequence."""
        import comfy.model_management
        from .sharp.gaussians import save_ply, save_ply_compressed, unproject_gaussians, Gaussians3D

        # Build orientation fix matrix once: OpenCV (Y-down, Z-forward) -> viewer (Y-up, Z-back)
        # model is a ModelPatcher from LoadSharpModel
        dtype = model.model.dtype if hasattr(model.model, 'dtype') else torch.float32
        memory_required = (1536 * 1536 * 6) * comfy.model_management.dtype_size(dtype)
        comfy.model_management.load_models_gpu([model], memory_required=memory_required)
        predictor = model.model
        device = model.load_device
        orientation_rotation = None
        if fix_orientation:
            orientation_rotation = torch.diag(
                torch.tensor([1., -1., -1.], device=device, dtype=torch.float32)
            )
        internal_shape = (1536, 1536)

        # Handle batch dimension
        if images.dim() == 3:
            images = images.unsqueeze(0)
        
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)

        batch_size = images.shape[0]
        if visible_depth is not None and visible_depth.shape != (batch_size, 1, *images.shape[1:3]):
            raise ValueError("Depth guidance must contain one map per source frame at its original size")
        stable_grid = temporal_layout == "stable_grid"
        if lean32 and (stable_grid or not compress):
            raise ValueError("Lean needs compressed independent frames")
        log(f"Processing {batch_size} frames at {fps} fps, compress={compress}, "
            f"stabilize_depth={stabilize_depth}, temporal_layout={temporal_layout}, "
            f"temporal_geometry={temporal_geometry}, geometry_ema_alpha={geometry_ema_alpha:.2f}, "
            f"temporal_depth={temporal_depth}, depth_ema_alpha={depth_ema_alpha:.2f}, "
            f"micro_batch_size={micro_batch_size}, profile_stages={profile_stages}")
        if mask is not None:
            log(f"Mask: {mask.shape[0]} frames")

        if batch_size < 2:
            raise ValueError("Animated splat requires at least 2 frames. Use SharpPredict for single images.")

        # Ensure output directory exists
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        timestamp = int(time.time() * 1000)
        output_filename = f"{output_prefix}_{timestamp}.splatstream"
        output_path = os.path.join(OUTPUT_DIR, output_filename)

        # Storage for all frames
        frame_data_list = []
        locked_intrinsics = None
        locked_f_px = None
        reference_median_depth = None
        depth_scales = []
        geometry_state = None
        depth_state = None
        temporal_diagnostics = []
        stage_totals = {
            "encode": 0.0,
            "depth_temporal": 0.0,
            "gaussian_decode": 0.0,
            "unproject": 0.0,
            "serialize": 0.0,
            "serialize_prepare": 0.0,
            "serialize_wait": 0.0,
        }

        inference_start = time.time()
        effective_micro_batch = max(1, min(int(micro_batch_size), batch_size))
        frame_index = 0
        output_height = None
        output_width = None
        stable_grid_shape = (predictor.output_resolution,) * 2 if stable_grid else None
        pending = []
        packing_started = 0.0

        def pack_frame(arrays):
            if lean32:
                from .sharp.gaussians import pack_lean32
                data, _ = pack_lean32(arrays)
            else:
                data, _ = pack_compressed_ply(arrays, stable_grid_shape)
            return data, time.perf_counter()

        def store_frame(index, num_gaussians, data):
            frame_data_list.append(data)
            log(f"Frame {index + 1}/{batch_size} - {num_gaussians:,} splats")

        def collect_batch():
            if not pending:
                return
            wait_start = time.perf_counter()
            packed_frames = [(index, count, *future.result()) for index, count, future in pending]
            stage_totals["serialize_wait"] += time.perf_counter() - wait_start
            stage_totals["serialize"] += max(finished for _, _, _, finished in packed_frames) - packing_started
            for index, count, data, _ in packed_frames:
                store_frame(index, count, data)
            pending.clear()

        with (ThreadPoolExecutor(max_workers=2) if compress else nullcontext()) as packers:
            while frame_index < batch_size:
                chunk_count = min(effective_micro_batch, batch_size - frame_index)
                frame_records = []

                for i in range(frame_index, frame_index + chunk_count):
                    # Extract one source frame for camera/mask bookkeeping. GPU
                    # inference below stacks these records into one micro-batch.
                    single_image = images[i:i + 1]
                    single_mask = None
                    if single_image.shape[-1] == 4:
                        extracted_alpha = single_image[..., 3]
                        if mask is None:
                            single_mask = extracted_alpha[0]
                        single_image = single_image[..., :3]

                    if mask is not None:
                        mask_idx = i if i < mask.shape[0] else mask.shape[0] - 1
                        single_mask = mask[mask_idx]

                    image_np = comfy_to_numpy_rgb(single_image)
                    height, width = image_np.shape[:2]
                    if output_height is None:
                        output_height, output_width = height, width
                    elif (height, width) != (output_height, output_width):
                        raise ValueError(
                            "Animated SHARP micro-batches require every frame to have "
                            f"the same size; frame 1 is {output_width}x{output_height}, "
                            f"frame {i + 1} is {width}x{height}."
                        )

                    if focal_length_px > 0:
                        f_px = focal_length_px
                        if i == 0:
                            log(f"Using focal_length_px directly: {f_px:.1f}px")
                    elif fov_degrees > 0:
                        import math
                        f_px = width / (2.0 * math.tan(math.radians(fov_degrees / 2.0)))
                        if i == 0:
                            log(f"Horizontal FOV {fov_degrees:.1f}° -> {f_px:.1f}px")
                    elif focal_length_mm > 0:
                        f_px = convert_focallength(width, height, focal_length_mm)
                    else:
                        f_px = convert_focallength(width, height, 30.0)

                    if lock_camera and locked_f_px is not None:
                        f_px = locked_f_px
                    if i == 0:
                        log(f"Frame size: {width}x{height}, focal: {f_px:.1f}px")
                        locked_f_px = f_px

                    frame_records.append({
                        "index": i,
                        "image": image_np,
                        "mask": single_mask,
                        "height": height,
                        "width": width,
                        "f_px": f_px,
                    })

                try:
                    (
                        chunk_results,
                        geometry_state,
                        depth_state,
                        chunk_stage_times,
                    ) = self._predict_chunk(
                        predictor,
                        frame_records,
                        device,
                        internal_shape,
                        temporal_geometry=temporal_geometry,
                        geometry_ema_alpha=geometry_ema_alpha,
                        geometry_state=geometry_state,
                        temporal_depth=temporal_depth,
                        depth_ema_alpha=depth_ema_alpha,
                        depth_state=depth_state,
                        profile_stages=profile_stages,
                        visible_depth=visible_depth[frame_index:frame_index + chunk_count] if visible_depth is not None else None,
                    )
                except RuntimeError as exc:
                    is_oom = "out of memory" in str(exc).lower()
                    if not is_oom or chunk_count <= 1:
                        raise
                    reduced = max(1, chunk_count // 2)
                    log(
                        f"Micro-batch {chunk_count} exceeded available GPU memory; "
                        f"retrying from frame {frame_index + 1} with {reduced}."
                    )
                    effective_micro_batch = reduced
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    continue

                for name, value in chunk_stage_times.items():
                    stage_totals[name] += value

                processed_frames = []
                for record, result in zip(frame_records, chunk_results):
                    i = record["index"]
                    gaussians, intrinsics, temporal_diagnostic = result
                    temporal_diagnostics.append(temporal_diagnostic)

                    if lock_camera and locked_intrinsics is not None:
                        intrinsics = locked_intrinsics
                    elif i == 0:
                        locked_intrinsics = intrinsics

                    if stabilize_depth:
                        z_values = gaussians.mean_vectors[0, :, 2]
                        valid_z = z_values[z_values > 0]
                        median_z = valid_z.median().item() if len(valid_z) > 0 else 1.0

                        if i == 0:
                            reference_median_depth = median_z
                            depth_scales.append(1.0)
                        else:
                            scale = reference_median_depth / median_z if median_z > 0 else 1.0
                            scale = max(0.5, min(2.0, scale))
                            depth_scales.append(scale)
                            if abs(scale - 1.0) > 0.001:
                                gaussians = Gaussians3D(
                                    mean_vectors=gaussians.mean_vectors * scale,
                                    singular_values=gaussians.singular_values * scale,
                                    quaternions=gaussians.quaternions,
                                    colors=gaussians.colors,
                                    opacities=gaussians.opacities,
                                )

                    if record["mask"] is not None:
                        gaussians = self._apply_mask(
                            gaussians,
                            record["mask"],
                            predictor.output_resolution,
                            device,
                            mask_threshold,
                            preserve_slots=stable_grid,
                        )

                    if orientation_rotation is not None:
                        gaussians = rotate_gaussians(gaussians, orientation_rotation)

                    num_gaussians = gaussians.mean_vectors.shape[1]
                    processed_frames.append((record, gaussians, num_gaussians))

                # The previous CPU batch packs while this batch runs on the GPU.
                collect_batch()
                for record, gaussians, num_gaussians in processed_frames:
                    start = time.perf_counter()
                    if packers is None:
                        data = self._gaussians_to_ply_bytes(gaussians)
                        stage_totals["serialize"] += time.perf_counter() - start
                        store_frame(record["index"], num_gaussians, data)
                    else:
                        arrays = prepare_compressed_ply(gaussians)
                        stage_totals["serialize_prepare"] += time.perf_counter() - start
                        if not pending:
                            packing_started = time.perf_counter()
                        future = packers.submit(pack_frame, arrays)
                        pending.append((record["index"], num_gaussians, future))

                frame_index += chunk_count
            collect_batch()

        inference_time = time.time() - inference_start
        log(f"Total inference: {inference_time:.2f}s ({inference_time/batch_size:.2f}s/frame)")
        if profile_stages:
            log(
                "Stage profile: "
                f"encode={stage_totals['encode']:.2f}s, "
                f"depth temporal={stage_totals['depth_temporal']:.2f}s, "
                f"Gaussian decode={stage_totals['gaussian_decode']:.2f}s, "
                f"unproject={stage_totals['unproject']:.2f}s, "
                f"pack={stage_totals['serialize']:.2f}s, "
                f"pack prep={stage_totals['serialize_prepare']:.2f}s, "
                f"waiting for pack={stage_totals['serialize_wait']:.2f}s"
            )

        if stabilize_depth and depth_scales:
            scale_arr = np.array(depth_scales)
            log(f"Depth stabilization: scale range {scale_arr.min():.4f}-{scale_arr.max():.4f}, "
                f"std {scale_arr.std():.4f}")

        if temporal_geometry == "ema_feature_stats" and temporal_diagnostics:
            corrections = np.asarray(
                [item["geometry_mean_correction"] for item in temporal_diagnostics],
                dtype=np.float64,
            )
            std_ratios = np.asarray(
                [item["geometry_std_ratio"] for item in temporal_diagnostics],
                dtype=np.float64,
            )
            depth_min = np.asarray(
                [item["depth_min"] for item in temporal_diagnostics],
                dtype=np.float64,
            )
            depth_q001 = np.asarray(
                [item["depth_q001"] for item in temporal_diagnostics],
                dtype=np.float64,
            )
            log(
                "Temporal geometry diagnostics: "
                f"mean correction avg/max={corrections.mean():.6f}/{corrections.max():.6f}, "
                f"std ratio range={std_ratios.min():.4f}-{std_ratios.max():.4f}, "
                f"raw depth min range={depth_min.min():.4f}-{depth_min.max():.4f}, "
                f"robust q0.1% range={depth_q001.min():.4f}-{depth_q001.max():.4f}"
            )

        if temporal_depth == "ema_decoder_stats" and temporal_diagnostics:
            corrections = np.asarray(
                [item["depth_feature_mean_correction"] for item in temporal_diagnostics],
                dtype=np.float64,
            )
            raw_min = np.asarray(
                [item["depth_min"] for item in temporal_diagnostics],
                dtype=np.float64,
            )
            stabilized_min = np.asarray(
                [item["stabilized_depth_min"] for item in temporal_diagnostics],
                dtype=np.float64,
            )
            log(
                "Temporal depth diagnostics: "
                f"feature correction avg/max={corrections.mean():.6f}/{corrections.max():.6f}, "
                f"raw min range={raw_min.min():.4f}-{raw_min.max():.4f}, "
                f"stabilized min range={stabilized_min.min():.4f}-{stabilized_min.max():.4f}"
            )

        # Build an indexed, byte-range-readable stream. Unlike the legacy ZIP,
        # the player can read the header and individual frames without first
        # downloading or expanding the entire animation.
        self._save_splatstream(
            output_path,
            frame_data_list,
            fps=fps,
            width=output_width,
            height=output_height,
            focal_length_px=locked_f_px,
            compress=compress,
            lean32=lean32,
            audio_offset_seconds=audio_offset_seconds,
            temporal_layout=temporal_layout,
            temporal_geometry=temporal_geometry,
            geometry_ema_alpha=geometry_ema_alpha,
            temporal_depth=temporal_depth,
            depth_ema_alpha=depth_ema_alpha,
            temporal_diagnostics=temporal_diagnostics,
            generation_profile={
                "requested_micro_batch_size": int(micro_batch_size),
                "effective_micro_batch_size": int(effective_micro_batch),
                "total_seconds": float(inference_time),
                "seconds_per_frame": float(inference_time / batch_size),
                "stages_seconds": {
                    name: float(value) for name, value in stage_totals.items()
                },
            } if profile_stages else None,
        )

        total_size = os.path.getsize(output_path)
        log(f"Saved: {output_path}")
        log(f"Total size: {total_size / (1024*1024):.2f} MB ({total_size / batch_size / 1024:.1f} KB/frame)")

        return (output_path,)

    @staticmethod
    def _slice_monodepth_output(monodepth_output, index: int):
        """Take one frame from a batched SHARP monodepth output."""
        return monodepth_output._replace(
            disparity=monodepth_output.disparity[index:index + 1],
            encoder_features=[
                feature[index:index + 1]
                for feature in monodepth_output.encoder_features
            ],
            decoder_features=monodepth_output.decoder_features[index:index + 1],
            output_features=[
                feature[index:index + 1]
                for feature in monodepth_output.output_features
            ],
            intermediate_features=[
                feature[index:index + 1]
                for feature in monodepth_output.intermediate_features
            ],
        )

    @staticmethod
    def _concat_monodepth_outputs(outputs):
        """Reassemble ordered single-frame outputs into one GPU batch."""
        if len(outputs) == 1:
            return outputs[0]
        first = outputs[0]

        def _concat_feature_lists(attribute: str):
            feature_lists = [getattr(item, attribute) for item in outputs]
            if not feature_lists[0]:
                return []
            return [
                torch.cat([features[i] for features in feature_lists], dim=0)
                for i in range(len(feature_lists[0]))
            ]

        return first._replace(
            disparity=torch.cat([item.disparity for item in outputs], dim=0),
            encoder_features=_concat_feature_lists("encoder_features"),
            decoder_features=torch.cat(
                [item.decoder_features for item in outputs], dim=0
            ),
            output_features=_concat_feature_lists("output_features"),
            intermediate_features=_concat_feature_lists("intermediate_features"),
        )

    @staticmethod
    def _slice_gaussians(gaussians, index: int):
        """Take one frame from a batched Gaussian structure."""
        return gaussians._replace(
            mean_vectors=gaussians.mean_vectors[index:index + 1],
            singular_values=gaussians.singular_values[index:index + 1],
            quaternions=gaussians.quaternions[index:index + 1],
            colors=gaussians.colors[index:index + 1],
            opacities=gaussians.opacities[index:index + 1],
        )

    def _predict_chunk(
        self,
        predictor,
        frame_records: list[dict],
        device: torch.device,
        internal_shape: tuple,
        temporal_geometry: str = "off",
        geometry_ema_alpha: float = 0.10,
        geometry_state=None,
        temporal_depth: str = "off",
        depth_ema_alpha: float = 0.10,
        depth_state=None,
        profile_stages: bool = False,
        visible_depth: torch.Tensor | None = None,
    ):
        """Run the expensive SHARP stages as a micro-batch.

        Temporal feature statistics are still updated in exact frame order.
        Default (non-temporal) Gaussian decoding is batched as well; the
        experimental geometry EMA retains its causal per-frame decode.
        """
        from .sharp.gaussians import unproject_gaussians

        images_pt = torch.stack([
            torch.from_numpy(record["image"].copy()).float().permute(2, 0, 1)
            / 255.0
            for record in frame_records
        ]).to(device)
        image_resized_pt = F.interpolate(
            images_pt,
            size=(internal_shape[1], internal_shape[0]),
            mode="bilinear",
            align_corners=True,
        )
        disparity_factors = torch.tensor(
            [record["f_px"] / record["width"] for record in frame_records],
            dtype=torch.float32,
            device=device,
        )

        use_cuda_events = profile_stages and device.type == "cuda"
        cuda_events = {}
        cpu_starts = {}
        stage_times = {
            "encode": 0.0,
            "depth_temporal": 0.0,
            "gaussian_decode": 0.0,
            "unproject": 0.0,
        }

        def _stage_start(name: str):
            if not profile_stages:
                return
            if use_cuda_events:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                cuda_events[name] = (start, end)
            else:
                cpu_starts[name] = time.perf_counter()

        def _stage_end(name: str):
            if not profile_stages:
                return
            if use_cuda_events:
                cuda_events[name][1].record()
            else:
                stage_times[name] += time.perf_counter() - cpu_starts[name]

        autocast = torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=device.type == "cuda",
        )

        _stage_start("encode")
        with autocast:
            monodepth_batch, _ = predictor.encode(image_resized_pt)
        _stage_end("encode")

        collect_diagnostics = temporal_depth != "off" or temporal_geometry != "off"
        diagnostics = []
        ordered_outputs = []
        _stage_start("depth_temporal")
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            for index in range(len(frame_records)):
                monodepth_output = self._slice_monodepth_output(
                    monodepth_batch, index
                )
                if collect_diagnostics:
                    raw_depth_diagnostic = self._measure_depth_map(
                        monodepth_output.disparity,
                        disparity_factors[index:index + 1],
                    )
                else:
                    raw_depth_diagnostic = {"min": 0.0, "q001": 0.0}

                if temporal_depth == "ema_decoder_stats":
                    (
                        monodepth_output,
                        depth_state,
                        depth_feature_diagnostic,
                    ) = self._stabilize_depth_decoder_features(
                        predictor,
                        monodepth_output,
                        depth_state,
                        depth_ema_alpha,
                    )
                else:
                    depth_state = None
                    depth_feature_diagnostic = {
                        "mean_correction": 0.0,
                        "std_ratio": 1.0,
                    }

                if collect_diagnostics:
                    stabilized_depth_diagnostic = self._measure_depth_map(
                        monodepth_output.disparity,
                        disparity_factors[index:index + 1],
                    )
                else:
                    stabilized_depth_diagnostic = raw_depth_diagnostic

                ordered_outputs.append(monodepth_output)
                diagnostics.append({
                    "depth_feature_mean_correction": depth_feature_diagnostic[
                        "mean_correction"
                    ],
                    "depth_feature_std_ratio": depth_feature_diagnostic["std_ratio"],
                    "depth_min": raw_depth_diagnostic["min"],
                    "depth_q001": raw_depth_diagnostic["q001"],
                    "stabilized_depth_min": stabilized_depth_diagnostic["min"],
                    "stabilized_depth_q001": stabilized_depth_diagnostic["q001"],
                })
        monodepth_batch = self._concat_monodepth_outputs(ordered_outputs)
        _stage_end("depth_temporal")

        _stage_start("gaussian_decode")
        if visible_depth is not None:
            visible_depth = resize_visible_depth(
                visible_depth.to(device, torch.float32), monodepth_batch.disparity.shape[-2:]
            )
        gaussian_batches = []
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            if temporal_geometry == "ema_feature_stats":
                for index, monodepth_output in enumerate(ordered_outputs):
                    (
                        gaussians_ndc,
                        geometry_state,
                        geometry_diagnostic,
                    ) = self._decode_geometry_ema(
                        predictor,
                        monodepth_output,
                        image_resized_pt[index:index + 1],
                        disparity_factors[index:index + 1],
                        geometry_state,
                        geometry_ema_alpha,
                        depth=visible_depth[index:index + 1] if visible_depth is not None else None,
                    )
                    gaussian_batches.append(gaussians_ndc)
                    diagnostics[index].update(geometry_diagnostic)
            else:
                geometry_state = None
                gaussians_ndc_batch = predictor.decode(
                    monodepth_batch,
                    image_resized_pt,
                    disparity_factors,
                    depth=visible_depth,
                )
                for index in range(len(frame_records)):
                    gaussian_batches.append(
                        self._slice_gaussians(gaussians_ndc_batch, index)
                    )
                    diagnostics[index].update({
                        "geometry_mean_correction": 0.0,
                        "geometry_std_ratio": 1.0,
                    })
        _stage_end("gaussian_decode")

        _stage_start("unproject")
        results = []
        for index, (record, gaussians_ndc) in enumerate(
            zip(frame_records, gaussian_batches)
        ):
            f_px = record["f_px"]
            width = record["width"]
            height = record["height"]
            intrinsics = torch.tensor(
                [
                    [f_px, 0, width / 2, 0],
                    [0, f_px, height / 2, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                ],
                dtype=torch.float32,
                device=device,
            )
            intrinsics_resized = intrinsics.clone()
            intrinsics_resized[0] *= internal_shape[0] / width
            intrinsics_resized[1] *= internal_shape[1] / height
            gaussians = unproject_gaussians(
                gaussians_ndc,
                torch.eye(4, device=device),
                intrinsics_resized,
                internal_shape,
            )
            results.append((gaussians, intrinsics, diagnostics[index]))
        _stage_end("unproject")

        if use_cuda_events:
            torch.cuda.synchronize(device)
            for name, (start, end) in cuda_events.items():
                stage_times[name] += start.elapsed_time(end) / 1000.0

        return results, geometry_state, depth_state, stage_times

    def _predict_frame(
        self,
        predictor,
        image: np.ndarray,
        f_px: float,
        device: torch.device,
        internal_shape: tuple,
        height: int,
        width: int,
        temporal_geometry: str = "off",
        geometry_ema_alpha: float = 0.10,
        geometry_state=None,
        temporal_depth: str = "off",
        depth_ema_alpha: float = 0.10,
        depth_state=None,
    ):
        """Run inference on a single frame."""
        from .sharp.gaussians import unproject_gaussians

        # Convert to tensor and normalize
        image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0

        # Resize to internal resolution
        image_resized_pt = F.interpolate(
            image_pt[None],
            size=(internal_shape[1], internal_shape[0]),
            mode="bilinear",
            align_corners=True,
        )

        disparity_factor = torch.tensor([f_px / width]).float().to(device)

        # Encode with autocast for faster inference. The depth intervention is
        # deliberately between SHARP's depth decoder and its original depth
        # head, before any Gaussian is initialized.
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            monodepth_output, _ = predictor.encode(image_resized_pt)
            collect_diagnostics = (
                temporal_depth != "off" or temporal_geometry != "off"
            )
            if collect_diagnostics:
                raw_depth_diagnostic = self._measure_depth_map(
                    monodepth_output.disparity, disparity_factor
                )
            else:
                raw_depth_diagnostic = {"min": 0.0, "q001": 0.0}

            if temporal_depth == "ema_decoder_stats":
                monodepth_output, depth_state, depth_feature_diagnostic = (
                    self._stabilize_depth_decoder_features(
                        predictor,
                        monodepth_output,
                        depth_state,
                        depth_ema_alpha,
                    )
                )
            else:
                depth_state = None
                depth_feature_diagnostic = {
                    "mean_correction": 0.0,
                    "std_ratio": 1.0,
                }

            if collect_diagnostics:
                stabilized_depth_diagnostic = self._measure_depth_map(
                    monodepth_output.disparity, disparity_factor
                )
            else:
                stabilized_depth_diagnostic = raw_depth_diagnostic

        # Decode with focal length. SHARP predicts geometry and texture through
        # separate heads. The experimental temporal path only steadies the
        # geometry feature statistics; texture/color/opacity bypass it.
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            if temporal_geometry == "ema_feature_stats":
                gaussians_ndc, geometry_state, geometry_diagnostic = self._decode_geometry_ema(
                    predictor,
                    monodepth_output,
                    image_resized_pt,
                    disparity_factor,
                    geometry_state,
                    geometry_ema_alpha,
                )
            else:
                gaussians_ndc = predictor.decode(
                    monodepth_output, image_resized_pt, disparity_factor
                )
                geometry_state = None
                geometry_diagnostic = {
                    "geometry_mean_correction": 0.0,
                    "geometry_std_ratio": 1.0,
                }

        temporal_diagnostic = {
            **geometry_diagnostic,
            "depth_feature_mean_correction": depth_feature_diagnostic["mean_correction"],
            "depth_feature_std_ratio": depth_feature_diagnostic["std_ratio"],
            "depth_min": raw_depth_diagnostic["min"],
            "depth_q001": raw_depth_diagnostic["q001"],
            "stabilized_depth_min": stabilized_depth_diagnostic["min"],
            "stabilized_depth_q001": stabilized_depth_diagnostic["q001"],
        }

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

        return gaussians, intrinsics, geometry_state, depth_state, temporal_diagnostic

    @staticmethod
    def _ema_normalize_features(
        features: torch.Tensor,
        previous_state,
        alpha: float,
    ):
        """Match spatial feature statistics to a causal running target."""
        features_fp32 = features.float()
        current_mean = features_fp32.mean(dim=(2, 3), keepdim=True)
        current_std = features_fp32.var(
            dim=(2, 3), correction=0, keepdim=True
        ).add_(1e-6).sqrt_()

        alpha = float(max(0.0, min(1.0, alpha)))
        if previous_state is None:
            ema_mean = current_mean.detach()
            ema_std = current_std.detach()
            stabilized = features
        else:
            previous_mean, previous_std = previous_state
            ema_mean = previous_mean.lerp(current_mean.detach(), alpha)
            ema_std = previous_std.lerp(current_std.detach(), alpha)
            stabilized = (
                (features_fp32 - current_mean)
                / current_std.clamp_min(1e-4)
                * ema_std
                + ema_mean
            ).to(dtype=features.dtype)

        diagnostic = {
            "mean_correction": (ema_mean - current_mean).abs().mean().item(),
            "std_ratio": (ema_std / current_std.clamp_min(1e-4)).mean().item(),
        }
        del features_fp32
        return stabilized, (ema_mean, ema_std), diagnostic

    @classmethod
    def _stabilize_depth_decoder_features(
        cls,
        predictor,
        monodepth_output,
        previous_state,
        alpha: float,
    ):
        """Re-run SHARP's own disparity head from temporally steadied features."""
        stabilized, state, diagnostic = cls._ema_normalize_features(
            monodepth_output.decoder_features,
            previous_state,
            alpha,
        )
        monodepth_model = predictor.monodepth_model
        disparity = monodepth_model.monodepth_predictor.head(stabilized)
        if monodepth_model.num_monodepth_layers == 2 and monodepth_model.sorting_monodepth:
            first_layer = disparity.max(dim=1, keepdims=True).values
            second_layer = disparity.min(dim=1, keepdims=True).values
            disparity = torch.cat([first_layer, second_layer], dim=1)

        output_features = monodepth_output.output_features
        if monodepth_model.return_decoder_features and output_features:
            output_features = [*output_features[:-1], stabilized]
        return monodepth_output._replace(
            disparity=disparity,
            decoder_features=stabilized,
            output_features=output_features,
        ), state, diagnostic

    @staticmethod
    def _measure_depth_map(
        disparity: torch.Tensor,
        disparity_factor: torch.Tensor,
    ) -> dict:
        depth = disparity_factor[:, None, None, None] / disparity.clamp(
            min=1e-4, max=1e4
        )
        sample = F.interpolate(
            depth,
            size=(192, 192),
            mode="nearest",
        ).float().flatten()
        return {
            "min": depth.amin().item(),
            "q001": torch.quantile(sample, 0.001).item(),
        }

    @staticmethod
    def _decode_geometry_ema(
        predictor,
        monodepth_output,
        image: torch.Tensor,
        disparity_factor: torch.Tensor,
        previous_state,
        alpha: float,
        depth: torch.Tensor | None = None,
    ):
        """Decode one frame while stabilizing only SHARP's geometry features.

        This is the non-learned, causal EMA baseline described by the DyFN
        family of methods, applied at SHARP's existing geometry/texture split.
        The first frame is bit-for-bit on the normal path up to floating-point
        roundoff; later frames retain their spatial feature pattern while their
        per-channel mean and standard deviation follow a stable running target.
        """
        disparity_factor_4d = disparity_factor[:, None, None, None]
        monodepth = disparity_factor_4d / monodepth_output.disparity.clamp(
            min=1e-4, max=1e4
        )
        monodepth, _ = predictor.depth_alignment(
            monodepth, depth, monodepth_output.decoder_features
        )

        init_output = predictor.init_model(image, monodepth)
        image_features = predictor.feature_model(
            init_output.feature_input,
            encodings=monodepth_output.output_features,
        )

        stabilized_geometry, state, feature_diagnostic = (
            SharpPredictAnimated._ema_normalize_features(
                image_features.geometry_features,
                previous_state,
                alpha,
            )
        )

        stabilized_features = image_features._replace(
            geometry_features=stabilized_geometry
        )
        delta_values = predictor.prediction_head(stabilized_features)
        gaussians = predictor.gaussian_composer(
            delta=delta_values,
            base_values=init_output.gaussian_base_values,
            global_scale=init_output.global_scale,
        )

        diagnostic = {
            "geometry_mean_correction": feature_diagnostic["mean_correction"],
            "geometry_std_ratio": feature_diagnostic["std_ratio"],
        }
        return gaussians, state, diagnostic

    def _apply_mask(
        self,
        gaussians,
        mask: torch.Tensor,
        output_resolution: int,
        device: torch.device,
        mask_threshold: float = 0.01,
        preserve_slots: bool = False,
    ):
        """Apply mask to filter out background gaussians with smooth opacity falloff."""
        from .sharp.gaussians import Gaussians3D

        # Downsample as area coverage so thin matte details contribute to the
        # Gaussian grid instead of being missed by point-like bilinear sampling.
        mask_tensor = mask.float().to(device)
        if mask_tensor.dim() == 2:
            mask_tensor = mask_tensor[None, None, ...]
        elif mask_tensor.dim() == 3:
            mask_tensor = mask_tensor[:, None, ...]
        
        mask_height, mask_width = mask_tensor.shape[-2:]
        if mask_height > output_resolution or mask_width > output_resolution:
            mask_resized = F.interpolate(
                mask_tensor,
                size=(output_resolution, output_resolution),
                mode="area",
            )
        elif mask_height != output_resolution or mask_width != output_resolution:
            mask_resized = F.interpolate(
                mask_tensor,
                size=(output_resolution, output_resolution),
                mode="bilinear",
                align_corners=False,
            )
        else:
            mask_resized = mask_tensor
        mask_flat = mask_resized.flatten()

        # Determine number of layers
        num_gaussians = gaussians.mean_vectors.shape[1]
        num_pixels = mask_flat.shape[0]
        num_layers = num_gaussians // num_pixels

        # Repeat mask for all layers
        mask_final = mask_flat.repeat(num_layers)

        alpha_coverage = mask_final.clamp(0.0, 1.0)

        modulated_opacities = gaussians.opacities.squeeze(0) * alpha_coverage

        if preserve_slots:
            # Temporal coding needs one stable identity per SHARP raster/layer
            # slot. Keep low/zero-alpha slots and let UNORM8 encode invisibility
            # instead of shifting every later index whenever the matte changes.
            return Gaussians3D(
                mean_vectors=gaussians.mean_vectors,
                singular_values=gaussians.singular_values,
                quaternions=gaussians.quaternions,
                colors=gaussians.colors,
                opacities=modulated_opacities.unsqueeze(0),
            )

        # Independent files may still omit numerical alpha noise.
        keep_indices = alpha_coverage >= mask_threshold

        return Gaussians3D(
            mean_vectors=gaussians.mean_vectors[:, keep_indices, :],
            singular_values=gaussians.singular_values[:, keep_indices, :],
            quaternions=gaussians.quaternions[:, keep_indices, :],
            colors=gaussians.colors[:, keep_indices, :],
            opacities=modulated_opacities[keep_indices].unsqueeze(0),
        )

    def _gaussians_to_ply_bytes(self, gaussians) -> bytes:
        """Serialize Gaussians as uncompressed PLY."""
        from .sharp import color_space as cs_utils
        from plyfile import PlyData, PlyElement

        def _inverse_sigmoid(tensor: torch.Tensor) -> torch.Tensor:
            return torch.log(tensor / (1.0 - tensor))


        xyz = gaussians.mean_vectors.flatten(0, 1).cpu().numpy()
        scale_logits = torch.log(gaussians.singular_values).flatten(0, 1).cpu().numpy()
        quaternions = gaussians.quaternions.flatten(0, 1).cpu().numpy()
        
        # Convert colors
        from .sharp.gaussians import convert_rgb_to_spherical_harmonics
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

    def _save_splatstream(
        self,
        output_path: str,
        frame_data_list: list,
        fps: float,
        width: int,
        height: int,
        focal_length_px: float,
        compress: bool,
        audio_offset_seconds: float = 0.0,
        temporal_layout: str = "independent_morton",
        temporal_geometry: str = "off",
        geometry_ema_alpha: float = 0.10,
        temporal_depth: str = "off",
        depth_ema_alpha: float = 0.10,
        temporal_diagnostics: list | None = None,
        generation_profile: dict | None = None,
        lean32: bool = False,
    ):
        """Write the EMS indexed animation container.

        Layout:
        - 8 bytes: ``EMSSPLAT`` magic
        - uint32 LE: version
        - uint32 LE: UTF-8 JSON manifest length
        - manifest
        - concatenated frame PLY payloads

        Frame offsets are relative to the payload section. The front-loaded
        index lets the Quest request only the two or three frames in its
        rolling buffer using ordinary HTTP Range requests.
        """
        frames = []
        offset = 0
        for frame_bytes in frame_data_list:
            info = {"offset": offset, "length": len(frame_bytes)}
            if lean32:
                n,h,k = struct.unpack_from("<III", frame_bytes, 4)
                info["decoded_length"] = h + 72*k + 16*n
            frames.append(info)
            offset += len(frame_bytes)

        frame_count = len(frame_data_list)
        manifest = {
            "format": "ems-splat-stream",
            "version": SPLATSTREAM_VERSION,
            "coordinate_system": "right-handed-y-up-negative-z-forward",
            "fps": float(fps),
            "frame_count": frame_count,
            "duration_seconds": frame_count / float(fps),
            "width": int(width),
            "height": int(height),
            "focal_length_px": float(focal_length_px),
            "compressed": bool(compress),
            "frame_encoding": "ems-lean32-v1" if lean32 else "supersplat-compressed-ply" if compress else "ply",
            "temporal_layout": temporal_layout,
            "temporal_geometry": temporal_geometry,
            "geometry_ema_alpha": float(geometry_ema_alpha),
            "temporal_depth": temporal_depth,
            "depth_ema_alpha": float(depth_ema_alpha),
            "sharp_temporal_diagnostics": {
                "geometry_mean_correction": [
                    float(item["geometry_mean_correction"])
                    for item in (temporal_diagnostics or [])
                ],
                "geometry_std_ratio": [
                    float(item["geometry_std_ratio"])
                    for item in (temporal_diagnostics or [])
                ],
                "raw_depth_min": [
                    float(item["depth_min"])
                    for item in (temporal_diagnostics or [])
                ],
                "robust_depth_q001": [
                    float(item["depth_q001"])
                    for item in (temporal_diagnostics or [])
                ],
                "depth_feature_mean_correction": [
                    float(item["depth_feature_mean_correction"])
                    for item in (temporal_diagnostics or [])
                ],
                "depth_feature_std_ratio": [
                    float(item["depth_feature_std_ratio"])
                    for item in (temporal_diagnostics or [])
                ],
                "stabilized_depth_min": [
                    float(item["stabilized_depth_min"])
                    for item in (temporal_diagnostics or [])
                ],
                "stabilized_depth_q001": [
                    float(item["stabilized_depth_q001"])
                    for item in (temporal_diagnostics or [])
                ],
            },
            "generation_profile": generation_profile,
            "audio_offset_seconds": max(0.0, float(audio_offset_seconds)),
            "frames": frames,
        }
        manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")

        with open(output_path, "wb") as stream:
            stream.write(SPLATSTREAM_MAGIC)
            stream.write(struct.pack("<II", SPLATSTREAM_VERSION, len(manifest_bytes)))
            stream.write(manifest_bytes)
            for frame_bytes in frame_data_list:
                stream.write(frame_bytes)


NODE_CLASS_MAPPINGS = {
    "SharpPredictAnimated": SharpPredictAnimated,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SharpPredictAnimated": "SHARP Predict Animated (Video to Splat Sequence)",
}
