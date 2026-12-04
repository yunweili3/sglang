import sys

import pytest
import torch

from sglang.kernels.ops.sampling.topk import radix_topk
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=25, stage="base-b-kernel-unit", runner_config="1-gpu-large")

_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("k", [1, 20, 2048, 2049, 4096])
@pytest.mark.parametrize("strided", [False, True])
def test_radix_topk_matches_torch(device, dtype, k, strided):
    g = torch.Generator(device=device).manual_seed(k)
    scores = torch.randn((37, 2 * 151936), generator=g, device=device).to(dtype)
    # A column slice is not contiguous; the op must still read it correctly.
    scores = scores[:, ::2] if strided else scores[:, :151936].contiguous()
    values, ids = radix_topk(scores, k)
    ref_values, _ = torch.topk(scores, k, dim=-1)
    assert ids.dtype == torch.int64
    torch.testing.assert_close(values, ref_values, rtol=0, atol=0)
    torch.testing.assert_close(scores.gather(-1, ids), ref_values, rtol=0, atol=0)
    assert torch.all(ids.sort(-1).values.diff(dim=-1) > 0)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("sorted_", [True, False])
def test_radix_topk_k_above_row_width_raises_like_torch(device, sorted_):
    # FlashInfer would pad the result with entries that are not in the row.
    scores = torch.randn((3, 10), device=device)
    for k in (11, 16, 64):
        with pytest.raises(RuntimeError):
            torch.topk(scores, k, dim=-1, sorted=sorted_)
        with pytest.raises(RuntimeError):
            radix_topk(scores, k, sorted=sorted_)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("k", [0, 1, 5])
def test_radix_topk_empty_batch_and_zero_k(device, k):
    for shape in ((0, 100), (4, 100)):
        if shape[0] and k:
            continue  # the ordinary case, covered above
        scores = torch.randn(shape, device=device)
        values, ids = radix_topk(scores, k)
        ref_values, ref_ids = torch.topk(scores, k, dim=-1)
        assert values.shape == ref_values.shape == (shape[0], k)
        assert ids.shape == ref_ids.shape and ids.dtype == torch.int64


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("layout", ["float64", "1d", "3d"])
def test_radix_topk_inputs_flashinfer_does_not_take(device, layout):
    g = torch.Generator(device=device).manual_seed(0)
    scores = torch.randn((6, 1000), generator=g, device=device)
    if layout == "float64":
        scores = scores.double()
    elif layout == "1d":
        scores = scores[0]
    else:
        scores = scores.view(2, 3, 1000)
    values, ids = radix_topk(scores, 7)
    ref_values, ref_ids = torch.topk(scores, 7, dim=-1)
    assert torch.equal(values, ref_values)
    assert torch.equal(ids, ref_ids)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
