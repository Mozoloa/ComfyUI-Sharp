"""SharpPredict node for ComfyUI-Sharp."""

import hashlib
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

log = logging.getLogger("sharp")

# Try to import ComfyUI folder_paths for output directory
try:
    import folder_paths
    OUTPUT_DIR = folder_paths.get_output_directory()
except ImportError:
    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")

from .utils.image import comfy_to_numpy_rgb, convert_focallength
from .sharp.gaussians import rotate_gaussians, save_ply, save_ply_compressed


# Global cache for encoded features (single image only)
_encode_cache = {
    "image_hash": None,
    "monodepth_output": None,
    "image_resized": None,
    "original_shape": None,
}


def _compute_image_hash(image_np: np.ndarray) -> str:
    """Compute hash of image for cache key."""
    return hashlib.sha256(image_np.tobytes()).hexdigest()[:16]


def resize_visible_depth(depth: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    # Depth Pro represents sky as infinite depth, which is zero inverse depth.
    inverse = torch.where(depth > 0, depth.clamp_min(1e-4).reciprocal(), torch.nan)
    return F.interpolate(inverse, size=size, mode="bilinear", align_corners=True).reciprocal()


class SharpPredict:
    """Run SHARP inference to generate 3D Gaussians from a single image or batch."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("SHARP_MODEL",),
                "image": ("IMAGE",),
            },
            "optional": {
                "mask": ("MASK",),
                "focal_length_mm": ("FLOAT", {
                    "default": 30.0,
                    "min": 0.0,
                    "max": 500.0,
                    "step": 0.1,
                    "tooltip": "Focal length in mm (35mm equivalent). 0 = auto (defaults to 30mm). Ignored if intrinsics, focal_length_px, or fov_degrees provided."
                }),
                "fov_degrees": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 180.0,
                    "step": 0.1,
                    "tooltip": "Horizontal FOV in degrees (e.g. from FOV Estimator node). Overrides focal_length_mm. 0 = disabled."
                }),
                "output_prefix": ("STRING", {
                    "default": "sharp",
                    "tooltip": "Prefix for output PLY filename or folder name for batches."
                }),
                "ply_path": ("STRING", {
                    "default": OUTPUT_DIR,
                    "tooltip": "Custom path for PLY file or folder. If empty, uses default location."
                }),
                "save_thumbnail": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Save a 128x128 center-cropped thumbnail next to PLY file."
                }),
                "compress": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Compress PLY file using SuperSplat format (smaller file size, lossy)."
                }),
                "lean32": ("BOOLEAN", {"default": False}),
                "mask_threshold": ("FLOAT", {
                    "default": 0.01,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "tooltip": "Alpha noise floor. Retained matte values are preserved without contrast remapping."
                }),
                "extrinsics": ("EXTRINSICS", {
                    "tooltip": "Camera extrinsics (from SamplePanorama). If batched, must match image batch size."
                }),
                "intrinsics": ("INTRINSICS", {
                    "tooltip": "Camera intrinsics (from SamplePanorama). Overrides focal_length_mm if provided."
                }),
                "focal_length_px": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 100000.0,
                    "step": 0.1,
                    "tooltip": "Focal length in pixels (e.g. from GeoCalib node). Overrides fov_degrees and focal_length_mm. 0 = disabled."
                }),
                "visible_depth": ("EMS_METRIC_DEPTH",),
                "fix_orientation": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Export in NGTY's canonical +Y-up, -Z-forward frame. Keep enabled for NGTY desktop and VR playback."
                }),
                "tilt_degrees": ("FLOAT", {
                    "default": 0.0,
                    "min": -90.0,
                    "max": 90.0,
                    "step": 0.1,
                    "tooltip": "Camera tilt/pitch in degrees (e.g. from GeoCalib). Rotates gaussians to correct for camera angle. 0 = no correction."
                }),
                "erp_image": ("IMAGE", {
                    "tooltip": "Optional 360 equirectangular image saved alongside PLY as skybox sidecar."
                }),
            }
        }

    RETURN_TYPES = ("STRING", "EXTRINSICS", "INTRINSICS", "INT", "INT",)
    RETURN_NAMES = ("ply_path", "extrinsics", "intrinsics", "image_width", "image_height",)
    FUNCTION = "predict"
    CATEGORY = "SHARP"
    OUTPUT_NODE = True
    DESCRIPTION = "Generate 3D Gaussian Splatting PLY file(s) from image(s) using SHARP. Batch input creates a folder with numbered PLY files."

    @torch.no_grad()
    def predict(
        self,
        model,
        image: torch.Tensor,
        mask: torch.Tensor = None,
        focal_length_px: float = 0.0,
        focal_length_mm: float = 0.0,
        fov_degrees: float = 0.0,
        output_prefix: str = "sharp",
        ply_path: str = "",
        save_thumbnail: bool = True,
        compress: bool = False,
        mask_threshold: float = 0.01,
        extrinsics: torch.Tensor = None,
        intrinsics: torch.Tensor = None,
        fix_orientation: bool = True,
        tilt_degrees: float = 0.0,
        erp_image: torch.Tensor = None,
        visible_depth: torch.Tensor | None = None,
        lean32: bool = False,
    ):
        """Run SHARP inference and save PLY file(s).

        For single image: saves {prefix}_{timestamp}.ply
        For batch: creates folder {prefix}_{timestamp}/ with 001.ply, 002.ply, etc.

        Features are cached per image - changing focal_length with same image is instant.

        If extrinsics/intrinsics are provided (from SamplePanorama), Gaussians are
        unprojected into world coordinates using those camera parameters.
        """
        import comfy.model_management
        import comfy.utils
        from .sharp.gaussians import unproject_gaussians

        # model is a ModelPatcher from LoadSharpModel
        dtype = model.model.dtype if hasattr(model.model, 'dtype') else torch.float32
        memory_required = (1536 * 1536 * 6) * comfy.model_management.dtype_size(dtype)
        comfy.model_management.load_models_gpu([model], memory_required=memory_required)
        predictor = model.model
        device = model.load_device

        # Handle batch dimension
        if image.dim() == 3:
            image = image.unsqueeze(0)

        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)

        batch_size = image.shape[0]
        if visible_depth is not None and batch_size != 1:
            raise ValueError("Visible depth guidance requires a single image")

        # Validate extrinsics batch size if provided
        has_camera_params = extrinsics is not None and intrinsics is not None
        if has_camera_params:
            if extrinsics.dim() == 2:
                extrinsics = extrinsics.unsqueeze(0)
            if extrinsics.shape[0] != batch_size:
                raise ValueError(f"Extrinsics batch size ({extrinsics.shape[0]}) must match image batch size ({batch_size})")
            log.info(f"Processing {batch_size} image(s) with provided camera parameters (panorama mode)")
        else:
            log.info(f"Processing {batch_size} image(s)")

        # Ensure output directory exists
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        timestamp = int(time.time() * 1000)

        # Determine extension
        ext = ".compressed.ply" if compress else ".ply"

        # Determine output path(s)
        if ply_path and ply_path.strip():
            custom_path = ply_path.strip()
            if batch_size == 1:
                ply_path_full = custom_path
                os.makedirs(os.path.dirname(ply_path_full), exist_ok=True)
                output_path = ply_path_full
                is_batch = False
            else:
                output_folder = custom_path
                os.makedirs(output_folder, exist_ok=True)
                output_path = output_folder
                is_batch = True
        else:
            if batch_size == 1:
                output_filename = f"{output_prefix}_{timestamp}{ext}"
                output_path = os.path.join(OUTPUT_DIR, output_filename)
                is_batch = False
            else:
                folder_name = f"{output_prefix}_{timestamp}"
                output_folder = os.path.join(OUTPUT_DIR, folder_name)
                os.makedirs(output_folder, exist_ok=True)
                output_path = output_folder
                is_batch = True

        all_ply_paths = []
        all_extrinsics = []
        all_intrinsics = []
        all_image_sizes = []

        inference_start = time.time()
        pbar = comfy.utils.ProgressBar(batch_size)

        for i in range(batch_size):
            comfy.model_management.throw_exception_if_processing_interrupted()
            single_image = image[i:i+1]

            # Handle RGBA input
            single_mask = None
            if single_image.shape[-1] == 4:
                extracted_alpha = single_image[..., 3]
                if mask is None:
                    log.info("Using alpha channel from image as mask.")
                    single_mask = extracted_alpha
                single_image = single_image[..., :3]

            image_np = comfy_to_numpy_rgb(single_image)
            height, width = image_np.shape[:2]

            if i == 0:
                log.info(f"Image size: {width}x{height}")

            # Get camera parameters for this image
            if has_camera_params:
                img_intrinsics = intrinsics.to(device)
                img_extrinsics = extrinsics[i].to(device)
                f_px = img_intrinsics[0, 0].item()
            elif focal_length_px > 0:
                f_px = focal_length_px
                if i == 0:
                    log.info(f"Using focal_length_px directly: {f_px:.1f}px")
                img_extrinsics = None
                img_intrinsics = None
            elif fov_degrees > 0:
                import math
                f_px = width / (2.0 * math.tan(math.radians(fov_degrees / 2.0)))
                if i == 0:
                    log.info(f"Horizontal FOV {fov_degrees:.1f}° -> {f_px:.1f}px")
                img_extrinsics = None
                img_intrinsics = None
            else:
                if focal_length_mm > 0:
                    f_px = convert_focallength(width, height, focal_length_mm)
                else:
                    f_px = convert_focallength(width, height, 30.0)
                img_extrinsics = None
                img_intrinsics = None

            # Keep an authoritative world-to-camera matrix for the exported
            # coordinate frame. This used to be replaced by identity in the
            # returned metadata, which made downstream viewers guess placement.
            output_world_to_camera = (
                img_extrinsics.to(device=device, dtype=torch.float32).clone()
                if img_extrinsics is not None
                else torch.eye(4, dtype=torch.float32, device=device)
            )

            if mask is not None:
                mask_idx = i if i < mask.shape[0] else 0
                single_mask = mask[mask_idx]

            # Run inference with caching
            log.info(f"Running inference on image {i+1}/{batch_size}...")
            gaussians = self._predict_image_cached(
                predictor, image_np, f_px, device,
                extrinsics=img_extrinsics,
                intrinsics=img_intrinsics,
                mask=single_mask,
                mask_threshold=mask_threshold,
                visible_depth=visible_depth,
            )

            # Apply orientation fix + tilt correction to gaussian coordinates
            if fix_orientation or tilt_degrees != 0.0:
                import math
                # Start with identity
                rot = torch.eye(3, dtype=torch.float32, device=device)
                # 180° X rotation: OpenCV (Y-down, Z-forward) -> viewer (Y-up, Z-back)
                if fix_orientation:
                    rot = torch.tensor([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=torch.float32, device=device)
                # Tilt correction: X-axis rotation
                if tilt_degrees != 0.0:
                    rad = math.radians(tilt_degrees)
                    c, s = math.cos(rad), math.sin(rad)
                    tilt_rot = torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=torch.float32, device=device)
                    rot = tilt_rot @ rot
                gaussians = rotate_gaussians(gaussians, rot)

                # Transforming the content is an active world-space operation, but
                # the capture camera also changes its *local basis* from OpenCV
                # (Y-down, +Z forward) to the viewer convention (Y-up, -Z forward).
                # Omitting the right-hand basis conversion made the saved camera
                # carry the 180-degree X flip a second time. NextPlayer then aligned
                # that invalid pose to the headset, placing content behind, below,
                # and upside down.
                transform_4x4 = torch.eye(4, dtype=torch.float32, device=device)
                transform_4x4[:3, :3] = rot
                viewer_camera_to_opencv = torch.eye(4, dtype=torch.float32, device=device)
                if fix_orientation:
                    viewer_camera_to_opencv[:3, :3] = torch.tensor(
                        [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
                        dtype=torch.float32,
                        device=device,
                    )
                source_camera_to_world = torch.linalg.inv(output_world_to_camera)
                canonical_camera_to_world = (
                    transform_4x4
                    @ source_camera_to_world
                    @ viewer_camera_to_opencv
                )
                output_world_to_camera = torch.linalg.inv(canonical_camera_to_world)
                parts = []
                if fix_orientation:
                    parts.append("orientation flip")
                if tilt_degrees != 0.0:
                    parts.append(f"tilt {tilt_degrees:.1f}°")
                log.info(f"Applied transform: {', '.join(parts)}")

            # Determine output filename
            if is_batch:
                ply_filename = f"{i+1:03d}{ext}"
                ply_path_out = os.path.join(output_folder, ply_filename)
            else:
                ply_path_out = output_path

            # Save PLY and get metadata
            if compress:
                metadata = save_ply_compressed(gaussians, Path(ply_path_out), f_px, (height, width), lean32=lean32)
            else:
                _, metadata = save_ply(gaussians, f_px, (height, width), Path(ply_path_out))
            if not metadata:
                raise ValueError("SHARP produced no exportable splats")

            # Save thumbnail
            if save_thumbnail:
                try:
                    pil_img = Image.fromarray(image_np)
                    min_dim = min(width, height)
                    left = (width - min_dim) // 2
                    top = (height - min_dim) // 2
                    right = left + min_dim
                    bottom = top + min_dim
                    thumb = pil_img.crop((left, top, right, bottom))
                    thumb = thumb.resize((128, 128), Image.LANCZOS)
                    thumb_path = os.path.splitext(ply_path_out)[0] + ".png"
                    thumb.save(thumb_path)
                    log.info(f"Saved thumbnail: {thumb_path}")
                except Exception as e:
                    log.warning(f"Failed to save thumbnail: {e}")

            # Save ERP sidecar (360 skybox)
            if erp_image is not None:
                try:
                    erp_idx = i if i < erp_image.shape[0] else 0
                    erp_np = (erp_image[erp_idx].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
                    erp_path = os.path.splitext(ply_path_out)[0] + "_env.jpg"
                    Image.fromarray(erp_np).save(erp_path, quality=90)
                    log.info(f"Saved ERP sidecar: {erp_path}")
                except Exception as e:
                    log.warning(f"Failed to save ERP sidecar: {e}")

            all_ply_paths.append(ply_path_out)
            all_extrinsics.append(output_world_to_camera.detach().cpu().tolist())
            all_intrinsics.append(
                img_intrinsics.detach().cpu().tolist()
                if img_intrinsics is not None
                else metadata["intrinsic"]
            )
            all_image_sizes.append((width, height))

            log.info(f"Saved: {ply_path_out} ({metadata['num_gaussians']:,} gaussians)")
            pbar.update(1)

        inference_time = time.time() - inference_start
        log.info(f"Total inference time: {inference_time:.2f}s ({inference_time/batch_size:.2f}s per image)")

        if is_batch:
            return (output_path, all_extrinsics[0], all_intrinsics[0], all_image_sizes[0][0], all_image_sizes[0][1],)
        else:
            return (output_path, all_extrinsics[0], all_intrinsics[0], all_image_sizes[0][0], all_image_sizes[0][1],)

    def _predict_image_cached(
        self,
        predictor,
        image: np.ndarray,
        f_px: float,
        device: torch.device,
        extrinsics: torch.Tensor = None,
        intrinsics: torch.Tensor = None,
        mask: torch.Tensor = None,
        mask_threshold: float = 0.01,
        visible_depth: torch.Tensor | None = None,
    ):
        """Predict Gaussians with caching of encoded features."""
        global _encode_cache
        import comfy.model_management
        from .sharp.gaussians import unproject_gaussians, Gaussians3D

        internal_shape = (1536, 1536)
        height, width = image.shape[:2]

        image_hash = _compute_image_hash(image)

        if _encode_cache["image_hash"] == image_hash:
            log.info("Cache hit - reusing encoded features (focal_length change is instant)")
            monodepth_output = _encode_cache["monodepth_output"]
            image_resized_pt = _encode_cache["image_resized"]
        else:
            log.info("Encoding...")

            _encode_cache["image_hash"] = None
            _encode_cache["monodepth_output"] = None
            _encode_cache["image_resized"] = None
            _encode_cache["original_shape"] = None

            image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0

            image_resized_pt = F.interpolate(
                image_pt[None],
                size=(internal_shape[1], internal_shape[0]),
                mode="bilinear",
                align_corners=True,
            )

            encode_start = time.time()
            monodepth_output, _ = predictor.encode(image_resized_pt)
            log.info(f"Encode time: {time.time() - encode_start:.2f}s")

            comfy.model_management.soft_empty_cache()

            _encode_cache["image_hash"] = image_hash
            _encode_cache["monodepth_output"] = monodepth_output
            _encode_cache["image_resized"] = image_resized_pt
            _encode_cache["original_shape"] = (height, width)

        disparity_factor = torch.tensor([f_px / width]).float().to(device)

        decode_start = time.time()
        depth = None
        if visible_depth is not None:
            depth = visible_depth.to(device=device, dtype=torch.float32)
            depth = resize_visible_depth(depth, monodepth_output.disparity.shape[-2:])
        gaussians_ndc = predictor.decode(
            monodepth_output, image_resized_pt, disparity_factor, depth=depth
        )
        log.info(f"Decode time: {time.time() - decode_start:.2f}s")

        if intrinsics is not None:
            unproj_intrinsics = intrinsics.clone()
        else:
            unproj_intrinsics = (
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

        intrinsics_resized = unproj_intrinsics.clone()
        intrinsics_resized[0] *= internal_shape[0] / width
        intrinsics_resized[1] *= internal_shape[1] / height

        if extrinsics is not None:
            unproj_extrinsics = extrinsics
        else:
            unproj_extrinsics = torch.eye(4, device=device)

        gaussians = unproject_gaussians(
            gaussians_ndc, unproj_extrinsics, intrinsics_resized, internal_shape
        )

        if mask is not None:
            out_res = predictor.output_resolution

            mask_tensor = mask.float().to(device)
            if mask_tensor.dim() == 2:
                mask_tensor = mask_tensor[None, None, ...]
            elif mask_tensor.dim() == 3:
                mask_tensor = mask_tensor[:, None, ...]

            # Preserve fractional coverage from fine matte details when reducing
            # the BiRefNet mask to SHARP's Gaussian grid. Bilinear point sampling
            # can miss thin hairs entirely; area interpolation integrates their
            # contribution over each output cell.
            mask_height, mask_width = mask_tensor.shape[-2:]
            if mask_height > out_res or mask_width > out_res:
                mask_resized = F.interpolate(
                    mask_tensor,
                    size=(out_res, out_res),
                    mode="area",
                )
            elif mask_height != out_res or mask_width != out_res:
                mask_resized = F.interpolate(
                    mask_tensor,
                    size=(out_res, out_res),
                    mode="bilinear",
                    align_corners=False,
                )
            else:
                mask_resized = mask_tensor
            mask_flat = mask_resized.flatten()

            num_gaussians = gaussians.mean_vectors.shape[1]
            num_pixels = mask_flat.shape[0]
            num_layers = num_gaussians // num_pixels

            mask_final = mask_flat.repeat(num_layers)
            alpha_coverage = mask_final.clamp(0.0, 1.0)
            keep_indices = alpha_coverage >= mask_threshold

            # The threshold is only a storage/noise floor. Do not stretch the
            # retained range: alpha=0.2 must remain 20% coverage, not be crushed
            # toward zero by a legacy semantic-mask cutoff.
            modulated_opacities = gaussians.opacities.squeeze(0) * alpha_coverage

            gaussians = Gaussians3D(
                mean_vectors=gaussians.mean_vectors[:, keep_indices, :],
                singular_values=gaussians.singular_values[:, keep_indices, :],
                quaternions=gaussians.quaternions[:, keep_indices, :],
                colors=gaussians.colors[:, keep_indices, :],
                opacities=modulated_opacities[keep_indices].unsqueeze(0),
            )

        return gaussians


NODE_CLASS_MAPPINGS = {
    "SharpPredict": SharpPredict,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SharpPredict": "SHARP Predict (Image to PLY)",
}
