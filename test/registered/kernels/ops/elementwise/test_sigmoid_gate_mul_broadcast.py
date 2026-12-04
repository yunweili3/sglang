import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=4, suite="base-a-jit-kernel-unit-test-amd")

DEVICE = "cuda"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 4096),
        (4, 4096),
        (8, 4096),
        (32, 8192),
        (1, 128),
        (16, 16384),
    ],
)
def test_sigmoid_gate_mul_broadcast_correctness(shape, dtype):
    from sglang.kernels.ops.elementwise.elementwise import (
        sigmoid_gate_mul_broadcast,
    )

    torch.manual_seed(42)
    bs, hidden_dim = shape
    x = torch.randn(shape, dtype=dtype, device=DEVICE)
    gate = torch.randn(bs, 1, dtype=dtype, device=DEVICE)

    ref = x * torch.sigmoid(gate.float()).to(dtype)
    out = sigmoid_gate_mul_broadcast(x, gate)

    rtol = 1e-2 if dtype == torch.bfloat16 else 1e-3
    atol = 2e-2 if dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("shape", [(4, 4096), (1, 128)])
def test_sigmoid_gate_mul_broadcast_does_not_modify_inputs(shape):
    from sglang.kernels.ops.elementwise.elementwise import (
        sigmoid_gate_mul_broadcast,
    )

    torch.manual_seed(42)
    bs, hidden_dim = shape
    x = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
    gate = torch.randn(bs, 1, dtype=torch.bfloat16, device=DEVICE)
    x_orig = x.clone()
    gate_orig = gate.clone()

    sigmoid_gate_mul_broadcast(x, gate)

    torch.testing.assert_close(x, x_orig, rtol=0, atol=0)
    torch.testing.assert_close(gate, gate_orig, rtol=0, atol=0)


def test_sigmoid_gate_mul_broadcast_output_dtype():
    from sglang.kernels.ops.elementwise.elementwise import (
        sigmoid_gate_mul_broadcast,
    )

    for dtype in [torch.bfloat16, torch.float16, torch.float32]:
        x = torch.randn(4, 4096, dtype=dtype, device=DEVICE)
        gate = torch.randn(4, 1, dtype=dtype, device=DEVICE)
        out = sigmoid_gate_mul_broadcast(x, gate)
        assert out.dtype == dtype, f"Expected {dtype}, got {out.dtype}"


def test_sigmoid_gate_mul_broadcast_contiguous_output():
    from sglang.kernels.ops.elementwise.elementwise import (
        sigmoid_gate_mul_broadcast,
    )

    x = torch.randn(4, 4096, dtype=torch.bfloat16, device=DEVICE)
    gate = torch.randn(4, 1, dtype=torch.bfloat16, device=DEVICE)
    out = sigmoid_gate_mul_broadcast(x, gate)
    assert out.is_contiguous()


def test_sigmoid_gate_mul_broadcast_strided_inputs():
    # x is the leading columns of a wider buffer; gate is one column of a table.
    from sglang.kernels.ops.elementwise.elementwise import (
        sigmoid_gate_mul_broadcast,
    )

    bs, hidden = 17, 512
    torch.manual_seed(0)
    x = torch.randn(bs, 2 * hidden, dtype=torch.float32, device=DEVICE)[:, :hidden]
    gate = torch.randn(bs, 3, dtype=torch.float32, device=DEVICE)[:, 1:2]
    assert not x.is_contiguous() and not gate.is_contiguous()
    ref = x * torch.sigmoid(gate)
    for x_in, gate_in in ((x, gate.contiguous()), (x.contiguous(), gate), (x, gate)):
        out = sigmoid_gate_mul_broadcast(x_in, gate_in)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
