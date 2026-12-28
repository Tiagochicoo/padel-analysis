"""The ways of running the two detection networks."""

TORCH, TORCH_HALF, TENSORRT = "torch", "torch-half", "tensorrt"
BACKENDS = (TORCH, TORCH_HALF, TENSORRT)
"""`torch` is the reference, in single precision. The other two compute in half precision:
same networks and weights, answers that differ slightly."""
