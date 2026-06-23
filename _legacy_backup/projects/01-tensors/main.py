"""
Project 01: Tensors
Practical implementation pairing with docs/en/01-basics/01-tensors.ipynb
"""

import torch
import numpy as np


def main():
    print("=" * 60)
    print("Project 01: Tensors")
    print("=" * 60)

    # Environment info
    print("\n[Environment]")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    # 1. Tensor creation
    print("\n[Tensor Creation]")

    # From Python list
    t1 = torch.tensor([1, 2, 3])
    print(f"From list: {t1}")

    # From NumPy array
    arr = np.array([1.0, 2.0, 3.0])
    t2 = torch.from_numpy(arr)
    print(f"From NumPy: {t2}")

    # Special creation functions
    zeros = torch.zeros(2, 3)
    ones = torch.ones(2, 3)
    eye = torch.eye(3)
    print(f"Zeros (2x3):\n{zeros}")
    print(f"Ones (2x3):\n{ones}")
    print(f"Identity (3x3):\n{eye}")

    # 2. Tensor properties
    print("\n[Tensor Properties]")

    t = torch.tensor([[1, 2, 3], [4, 5, 6]])
    print(f"Tensor:\n{t}")
    print(f"Shape: {t.shape}")
    print(f"Dtype: {t.dtype}")
    print(f"Device: {t.device}")
    print(f"Number of dimensions: {t.ndim}")
    print(f"Total elements: {t.numel()}")

    # 3. Different dtypes
    print("\n[Data Types]")

    float32 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    float64 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    int32 = torch.tensor([1, 2, 3], dtype=torch.int32)
    bool_tensor = torch.tensor([True, False, True], dtype=torch.bool)

    print(f"float32: {float32.dtype}")
    print(f"float64: {float64.dtype}")
    print(f"int32: {int32.dtype}")
    print(f"bool: {bool_tensor.dtype}")

    # 4. Basic operations
    print("\n[Basic Operations]")

    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([4.0, 5.0, 6.0])

    print(f"a + b = {a + b}")
    print(f"a - b = {a - b}")
    print(f"a * b = {a * b}")
    print(f"a / b = {a / b}")
    print(f"a ** 2 = {a ** 2}")
    print(f"dot(a, b) = {torch.dot(a, b)}")

    # In-place operation
    c = torch.tensor([1, 2, 3])
    print(f"Before add_: {c}")
    c.add_(5)
    print(f"After add_(5): {c}")

    # Reshaping
    t_flat = torch.arange(12)
    t_reshaped = t_flat.reshape(3, 4)
    print(f"Original shape: {t_flat.shape}")
    print(f"Reshaped to (3, 4):\n{t_reshaped}")

    # Indexing
    t_index = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    print(f"Original:\n{t_index}")
    print(f"First row: {t_index[0]}")
    print(f"Second column: {t_index[:, 1]}")
    print(f"Element [1,2]: {t_index[1, 2]}")

    # Aggregation
    t_agg = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    print(f"Sum: {t_agg.sum()}")
    print(f"Mean: {t_agg.mean()}")
    print(f"Max: {t_agg.max()}")
    print(f"Min: {t_agg.min()}")
    print(f"Sum along dim 0: {t_agg.sum(dim=0)}")
    print(f"Sum along dim 1: {t_agg.sum(dim=1)}")

    # 5. NumPy interoperability
    print("\n[NumPy Interoperability]")

    # Tensor to NumPy
    t_to_np = torch.tensor([1, 2, 3])
    arr_from_t = t_to_np.numpy()
    print(f"Tensor to NumPy: {arr_from_t}, type: {type(arr_from_t)}")

    # NumPy to Tensor
    arr_to_t = np.array([1.0, 2.0, 3.0])
    t_from_arr = torch.from_numpy(arr_to_t)
    print(f"NumPy to Tensor: {t_from_arr}, type: {type(t_from_arr)}")

    # Memory sharing
    arr_shared = np.array([1, 2, 3])
    t_shared = torch.from_numpy(arr_shared)
    arr_shared[0] = 999
    print(f"Memory sharing - NumPy modified: {t_shared}")

    # Breaking sharing with clone
    arr_no_share = np.array([1, 2, 3])
    t_no_share = torch.from_numpy(arr_no_share).clone()
    t_no_share[0] = 999
    print(f"With clone - NumPy unchanged: {arr_no_share}")

    # 6. Device handling
    print("\n[Device Handling]")

    cpu_tensor = torch.tensor([1, 2, 3])
    print(f"CPU tensor device: {cpu_tensor.device}")

    if torch.cuda.is_available():
        gpu_tensor = torch.tensor([4, 5, 6], device="cuda")
        print(f"GPU tensor device: {gpu_tensor.device}")

        moved_to_gpu = cpu_tensor.to("cuda")
        print(f"Moved to GPU device: {moved_to_gpu.device}")

        moved_back = moved_to_gpu.cpu()
        print(f"Moved back to CPU device: {moved_back.device}")
    else:
        print("CUDA not available. GPU examples skipped.")

    print("\n" + "=" * 60)
    print("Done. All tensor concepts demonstrated.")
    print("=" * 60)


if __name__ == "__main__":
    main()
