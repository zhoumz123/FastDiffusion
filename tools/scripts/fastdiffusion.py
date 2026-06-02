"""
FastDiffusion Python bindings via ctypes
Video generation pipeline for Wan model
"""
import ctypes
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple


class FastDiffusionPipeline:
    """
    FastDiffusion Pipeline for Wan video generation model.

    Example usage:
        pipe = FastDiffusionPipeline("/path/to/wan/model", gpu_ids=[0])
        pipe.prepare(context_emb, ref_latent, mask)
        frames = pipe.generate_chunk(audio_emb, seed=42)
    """

    def __init__(self, model_dir: str, gpu_ids: Optional[List[int]] = None):
        """
        Initialize the FastDiffusion pipeline.

        Args:
            model_dir: Path to the model directory containing safetensors files
            gpu_ids: List of GPU device IDs to use (default: [0])
        """
        if gpu_ids is None:
            gpu_ids = [0]

        # Find the library
        lib_path = Path(__file__).parent.parent.parent / "build" / "libfastdiffusion.so"
        if not lib_path.exists():
            lib_path = Path(__file__).parent.parent / "libfastdiffusion.so"
        if not lib_path.exists():
            raise FileNotFoundError(f"Could not find libfastdiffusion.so. Searched: {lib_path}")

        self._lib = ctypes.CDLL(str(lib_path))

        # Setup function signatures
        self._lib.fastdiffusion_create_pipeline.restype = ctypes.c_void_p
        self._lib.fastdiffusion_create_pipeline.argtypes = [
            ctypes.c_char_p,  # model_dir
            ctypes.POINTER(ctypes.c_int),  # gpu_ids
            ctypes.c_int,  # num_gpus
        ]

        self._handle = self._lib.fastdiffusion_create_pipeline(
            model_dir.encode(),
            (ctypes.c_int * len(gpu_ids))(*gpu_ids),
            len(gpu_ids),
        )

        if not self._handle:
            raise RuntimeError("Failed to create FastDiffusion pipeline")

    def prepare(
        self,
        context_emb: np.ndarray,
        ref_latent: np.ndarray,
        mask: np.ndarray
    ):
        """
        Prepare the pipeline with context embeddings and reference latent.

        Args:
            context_emb: Context embedding [1, tokens, dim]
            ref_latent: Reference latent [1, C, T, H, W]
            mask: Mask tensor [1, C, T, H, W]
        """
        ctx = np.ascontiguousarray(context_emb, dtype=np.float32)
        ref = np.ascontiguousarray(ref_latent, dtype=np.float32)
        m = np.ascontiguousarray(mask, dtype=np.float32)

        self._lib.fastdiffusion_prepare(
            self._handle,
            ctx.ctypes.data,
            ctypes.c_int(ctx.shape[1]),  # ctxTokens
            ctypes.c_int(ctx.shape[2]),  # ctxDim
            ref.ctypes.data,
            ctypes.c_int(ref.shape[1]),  # refC
            ctypes.c_int(ref.shape[2]),  # refT
            ctypes.c_int(ref.shape[3]),  # refH
            ctypes.c_int(ref.shape[4]),  # refW
            m.ctypes.data,
            ctypes.c_int(m.shape[1]),   # maskC
            ctypes.c_int(m.shape[2]),   # maskT
            ctypes.c_int(m.shape[3]),   # maskH
            ctypes.c_int(m.shape[4]),   # maskW
        )

    def generate_chunk(
        self,
        audio_emb: np.ndarray,
        seed: int = 42,
        output_shape: Optional[Tuple] = None
    ) -> np.ndarray:
        """
        Generate a chunk of video frames.

        Args:
            audio_emb: Audio embedding [1, T, ctx_tokens, dim]
            seed: Random seed for generation
            output_shape: Expected output shape (default: auto-detect)

        Returns:
            Generated video frames as numpy array
        """
        audio = np.ascontiguousarray(audio_emb, dtype=np.float32)

        # Default output shape for Wan 14B
        if output_shape is None:
            output_shape = (1, 3, 33, 624, 1056)  # [B, C, T, H, W]

        out_size = int(np.prod(output_shape)) * 4  # 4 bytes per float32
        out_buf = ctypes.create_string_buffer(out_size)

        self._lib.fastdiffusion_generate_chunk(
            self._handle,
            audio.ctypes.data,
            ctypes.c_int(audio.shape[1]),  # audioT
            ctypes.c_int(audio.shape[2]),  # audioCtxTokens
            ctypes.c_int(audio.shape[3]),  # audioDim
            out_buf,
            ctypes.c_int(out_size),
        )

        return np.frombuffer(out_buf.raw, dtype=np.float32).reshape(output_shape)

    def set_seed(self, seed: int):
        """Set the random seed for generation."""
        self._lib.fastdiffusion_set_seed(self._handle, ctypes.c_uint64(seed))

    def set_motion_frames(self, frames: np.ndarray):
        """Set motion frames for conditional generation."""
        f = np.ascontiguousarray(frames, dtype=np.float32)
        self._lib.fastdiffusion_set_motion_frames(
            self._handle,
            f.ctypes.data,
            ctypes.c_int(f.shape[1]),  # C
            ctypes.c_int(f.shape[2]),  # T
            ctypes.c_int(f.shape[3]),  # H
            ctypes.c_int(f.shape[4]),  # W
        )

    def get_motion_frames(self, shape: Tuple) -> np.ndarray:
        """Get current motion frames."""
        size = int(np.prod(shape[1:])) * 4
        buf = ctypes.create_string_buffer(size)
        self._lib.fastdiffusion_get_motion_frames(
            self._handle,
            buf,
            ctypes.c_int(size),
        )
        return np.frombuffer(buf.raw, dtype=np.float32).reshape(shape)

    def __del__(self):
        """Clean up pipeline resources."""
        if hasattr(self, "_handle") and self._handle:
            self._lib.fastdiffusion_destroy_pipeline(self._handle)


def test_pipeline():
    """Test function for FastDiffusion pipeline."""
    import os

    # Example test (requires actual model)
    model_dir = os.environ.get("FASTDIFF_MODEL_DIR", "/path/to/model")

    if not os.path.exists(model_dir):
        print(f"Model directory not found: {model_dir}")
        print("Set FASTDIFF_MODEL_DIR environment variable to test with real model")
        return

    try:
        pipe = FastDiffusionPipeline(model_dir, gpu_ids=[0])
        print("Pipeline created successfully")

        # Create dummy inputs for testing
        context_emb = np.random.randn(1, 512, 4096).astype(np.float32)
        ref_latent = np.random.randn(1, 16, 33, 56, 96).astype(np.float32)
        mask = np.zeros((1, 1, 33, 56, 96), dtype=np.float32)

        pipe.prepare(context_emb, ref_latent, mask)
        print("Pipeline prepared successfully")

        audio_emb = np.random.randn(1, 5, 512, 256).astype(np.float32)
        frames = pipe.generate_chunk(audio_emb, seed=42)
        print(f"Generated frames shape: {frames.shape}")

        print("Test passed!")

    except Exception as e:
        print(f"Test failed: {e}")


if __name__ == "__main__":
    test_pipeline()
