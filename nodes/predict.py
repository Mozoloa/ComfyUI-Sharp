"""SharpPredict node for ComfyUI-Sharp."""

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Try to import ComfyUI folder_paths for output directory
try:
    import folder_paths
    OUTPUT_DIR = folder_paths.get_output_directory()
except ImportError:
    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "output")

from ..utils.image import comfy_to_numpy_rgb, convert_focallength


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
                    "tooltip": "Focal length in mm (35mm equivalent). 0 = auto (defaults to 30mm)."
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
                "mask_threshold": ("FLOAT", {
                    "default": 0.05,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "tooltip": "Splats with mask value below this are deleted. Higher = more aggressive removal."
                }),
            }
        }

    RETURN_TYPES = ("STRING", "EXTRINSICS", "INTRINSICS",)
    RETURN_NAMES = ("ply_path", "extrinsics", "intrinsics",)
    FUNCTION = "predict"
    CATEGORY = "SHARP"
    OUTPUT_NODE = True
    DESCRIPTION = "Generate 3D Gaussian Splatting PLY file(s) from image(s) using SHARP. Batch input creates a folder with numbered PLY files."

    @torch.no_grad()
    def predict(
        self,
        model: dict,
        image: torch.Tensor,
        mask: torch.Tensor = None,
        focal_length_mm: float = 0.0,
        output_prefix: str = "sharp",
        ply_path: str = "",
        save_thumbnail: bool = True,
        compress: bool = False,
        mask_threshold: float = 0.05,
    ):
        """Run SHARP inference and save PLY file(s).

        For single image: saves {prefix}_{timestamp}.ply
        For batch: creates folder {prefix}_{timestamp}/ with 001.ply, 002.ply, etc.

        Features are cached per image - changing focal_length with same image is instant.
        """
        from sharp.utils.gaussians import save_ply, save_ply_compressed, unproject_gaussians

        predictor = model["predictor"]
        device = torch.device(model["device"])

        # Handle batch dimension
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)
            # Ensure mask batch size matches image batch size if possible
            # (ComfyUI usually handles this but good to be safe)

        batch_size = image.shape[0]
        print(f"[SHARP] Processing {batch_size} image(s)")

        # Ensure output directory exists
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        timestamp = int(time.time() * 1000)
        
        # Determine extension
        ext = ".compressed.ply" if compress else ".ply"

        # Determine output path(s)
        if ply_path and ply_path.strip():
            custom_path = ply_path.strip()
            if batch_size == 1:
                # Single image: use as full PLY path
                ply_path_full = custom_path
                os.makedirs(os.path.dirname(ply_path_full), exist_ok=True)
                output_path = ply_path_full
                is_batch = False
            else:
                # Multiple images: use as folder path
                output_folder = custom_path
                os.makedirs(output_folder, exist_ok=True)
                output_path = output_folder
                is_batch = True
        else:
            # Default logic
            if batch_size == 1:
                # Single image: save directly as PLY file
                output_filename = f"{output_prefix}_{timestamp}{ext}"
                output_path = os.path.join(OUTPUT_DIR, output_filename)
                is_batch = False
            else:
                # Multiple images: create folder
                folder_name = f"{output_prefix}_{timestamp}"
                output_folder = os.path.join(OUTPUT_DIR, folder_name)
                os.makedirs(output_folder, exist_ok=True)
                output_path = output_folder
                is_batch = True

        all_ply_paths = []
        all_extrinsics = []
        all_intrinsics = []

        inference_start = time.time()

        for i in range(batch_size):
            # Extract single image from batch
            single_image = image[i:i+1]
            
            # Handle RGBA input
            single_mask = None
            if single_image.shape[-1] == 4:
                # Extract alpha channel (0-1, where 1 is opaque)
                # [1, H, W, 4] -> [1, H, W]
                extracted_alpha = single_image[..., 3]
                
                # Use as mask if no explicit mask provided
                if mask is None:
                    print(f"[SHARP] Using alpha channel from image as mask.")
                    single_mask = extracted_alpha
                
                # Convert to RGB for inference
                single_image = single_image[..., :3]
            
            image_np = comfy_to_numpy_rgb(single_image)
            height, width = image_np.shape[:2]

            if i == 0:
                print(f"[SHARP] Image size: {width}x{height}")

            # Determine focal length in pixels
            if focal_length_mm > 0:
                f_px = convert_focallength(width, height, focal_length_mm)
            else:
                f_px = convert_focallength(width, height, 30.0)

            if mask is not None:
                # Handle mask batching - if mask has fewer frames, repeat last or cycle?
                # Standard Comfy behavior is usually 1:1 or broadcast 1 to N.
                mask_idx = i if i < mask.shape[0] else 0
                single_mask = mask[mask_idx]

            # Run inference with caching
            print(f"[SHARP] Running inference on image {i+1}/{batch_size}...")
            gaussians = self._predict_image_cached(predictor, image_np, f_px, device, mask=single_mask, mask_threshold=mask_threshold)

            # Determine output filename
            if is_batch:
                ply_filename = f"{i+1:03d}{ext}"
                ply_path = os.path.join(output_folder, ply_filename)
            else:
                ply_path = output_path

            # Save PLY and get metadata
            if compress:
                metadata = save_ply_compressed(gaussians, Path(ply_path), f_px, (height, width))
            else:
                _, metadata = save_ply(gaussians, f_px, (height, width), Path(ply_path))

            # Save thumbnail
            if save_thumbnail:
                try:
                    # Convert numpy array to PIL Image
                    pil_img = Image.fromarray(image_np)
                    
                    # Calculate crop box for center square
                    min_dim = min(width, height)
                    left = (width - min_dim) // 2
                    top = (height - min_dim) // 2
                    right = left + min_dim
                    bottom = top + min_dim
                    
                    # Crop and resize
                    thumb = pil_img.crop((left, top, right, bottom))
                    thumb = thumb.resize((128, 128), Image.LANCZOS)
                    
                    # Save with same name as PLY but .png extension next to PLY
                    thumb_path = os.path.splitext(ply_path)[0] + ".png"
                    thumb.save(thumb_path)
                    print(f"[SHARP] Saved thumbnail: {thumb_path}")
                except Exception as e:
                    print(f"[SHARP] Failed to save thumbnail: {e}")

            all_ply_paths.append(ply_path)
            all_extrinsics.append(metadata["extrinsic"])
            all_intrinsics.append(metadata["intrinsic"])

            print(f"[SHARP] Saved: {ply_path} ({metadata['num_gaussians']:,} gaussians)")

        inference_time = time.time() - inference_start
        print(f"[SHARP] Total inference time: {inference_time:.2f}s ({inference_time/batch_size:.2f}s per image)")

        # Return values
        if is_batch:
            # For batch: return folder path, and first image's camera params
            # (assuming all images have same camera - user can override)
            return (output_path, all_extrinsics[0], all_intrinsics[0],)
        else:
            # For single image: return PLY path and camera params
            return (output_path, all_extrinsics[0], all_intrinsics[0],)

    def _predict_image_cached(
        self,
        predictor,
        image: np.ndarray,
        f_px: float,
        device: torch.device,
        mask: torch.Tensor = None,
        mask_threshold: float = 0.05,
    ):
        """Predict Gaussians with caching of encoded features.

        The expensive encode step is cached per image.
        Changing focal_length reuses cached features (instant).
        """
        global _encode_cache
        from sharp.utils.gaussians import unproject_gaussians, Gaussians3D

        internal_shape = (1536, 1536)
        height, width = image.shape[:2]

        # Compute image hash for cache
        image_hash = _compute_image_hash(image)

        # Check cache
        if _encode_cache["image_hash"] == image_hash:
            # Cache hit - reuse encoded features
            print(f"[SHARP] Cache hit - reusing encoded features (focal_length change is instant)")
            monodepth_output = _encode_cache["monodepth_output"]
            image_resized_pt = _encode_cache["image_resized"]
        else:
            # Cache miss - need to encode
            print(f"[SHARP] Cache miss - running encoder (this is the slow part)...")

            # Clear old cache
            _encode_cache["image_hash"] = None
            _encode_cache["monodepth_output"] = None
            _encode_cache["image_resized"] = None
            _encode_cache["original_shape"] = None

            # Convert to tensor and normalize
            image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0

            # Resize to internal resolution
            image_resized_pt = F.interpolate(
                image_pt[None],
                size=(internal_shape[1], internal_shape[0]),
                mode="bilinear",
                align_corners=True,
            )

            # Encode (expensive)
            encode_start = time.time()
            monodepth_output, _ = predictor.encode(image_resized_pt)
            encode_time = time.time() - encode_start
            print(f"[SHARP] Encode time: {encode_time:.2f}s")

            # Update cache
            _encode_cache["image_hash"] = image_hash
            _encode_cache["monodepth_output"] = monodepth_output
            _encode_cache["image_resized"] = image_resized_pt
            _encode_cache["original_shape"] = (height, width)

        # Decode (cheap) - always run with current focal length
        disparity_factor = torch.tensor([f_px / width]).float().to(device)

        decode_start = time.time()
        gaussians_ndc = predictor.decode(monodepth_output, image_resized_pt, disparity_factor)
        decode_time = time.time() - decode_start
        print(f"[SHARP] Decode time: {decode_time:.2f}s")

        # Build intrinsics for unprojection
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

        # Convert Gaussians to metric space
        gaussians = unproject_gaussians(
            gaussians_ndc, torch.eye(4).to(device), intrinsics_resized, internal_shape
        )

        if mask is not None:
            # Resize mask to output resolution with bilinear for smooth edges
            out_res = predictor.output_resolution

            # Mask is [H, W], add batch and channel dims: [1, 1, H, W]
            mask_tensor = mask.float().to(device)
            if mask_tensor.dim() == 2:
                 mask_tensor = mask_tensor[None, None, ...]
            elif mask_tensor.dim() == 3:
                 mask_tensor = mask_tensor[:, None, ...]
            
            mask_resized = F.interpolate(
                mask_tensor,
                size=(out_res, out_res),
                mode="bilinear",
                align_corners=False,
            )
            # Flatten mask: [1, 1, H, W] -> [H*W]
            mask_flat = mask_resized.flatten()

            # Determine number of layers
            num_gaussians = gaussians.mean_vectors.shape[1]
            num_pixels = mask_flat.shape[0]
            num_layers = num_gaussians // num_pixels

            # Repeat mask for all layers: [N*H*W]
            mask_final = mask_flat.repeat(num_layers)

            # Filter out splats below threshold (removes invisible bloat)
            keep_indices = mask_final >= mask_threshold

            # Remap mask values from [threshold, 1] to [0, 1] for smooth falloff
            # This ensures splats at the threshold edge start at 0 opacity
            mask_remapped = (mask_final - mask_threshold) / (1.0 - mask_threshold + 1e-6)
            mask_remapped = mask_remapped.clamp(0.0, 1.0)

            # Modulate opacity by remapped mask value
            modulated_opacities = gaussians.opacities.squeeze(0) * mask_remapped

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
