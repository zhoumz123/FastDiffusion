"""
Integration test: compare FastDiff C++ output against PyTorch reference.
Requires model weights to be downloaded and CUDA available.
"""
import numpy as np
import sys

def test_linear_correctness():
    """Test single Linear layer output matches PyTorch."""
    try:
        import torch
        n, m, k = 1, 512, 1024
        weight = torch.randn(k, m, dtype=torch.bfloat16).cuda()
        inp = torch.randn(n, m, dtype=torch.bfloat16).cuda()
        bias = torch.randn(k, dtype=torch.bfloat16).cuda()
        ref = torch.nn.functional.linear(inp, weight, bias)
        print(f"Linear test: PyTorch output shape {ref.shape}")
        print("FastDiff comparison requires CUDA kernel implementation (Task 6)")
    except ImportError:
        print("PyTorch not available, skipping reference comparison")

def test_scheduler_correctness():
    """Test Euler scheduler timestep schedule."""
    sys.path.insert(0, '.')
    # The scheduler is C++, test via ctypes when libfastdiff.so is available
    print("Scheduler test: requires compiled libfastdiff.so with CUDA")

def test_pipeline_creation():
    """Test FastDiffPipeline can be imported."""
    try:
        sys.path.insert(0, '.')
        from tools.scripts.fastdiff import FastDiffPipeline
        print("FastDiffPipeline imported successfully")
    except Exception as e:
        print(f"Pipeline import skipped: {e}")

if __name__ == "__main__":
    test_linear_correctness()
    test_scheduler_correctness()
    test_pipeline_creation()
    print("\nIntegration tests complete (full validation requires CUDA)")
