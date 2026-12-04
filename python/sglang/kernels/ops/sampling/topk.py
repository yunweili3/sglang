"""Row-wise top-k of a score matrix, resolved once per platform."""

from __future__ import annotations

import torch

from sglang._lazy_import import LazyImport
from sglang.srt.utils import is_flashinfer_available

if is_flashinfer_available():
    # Resolved on first call, like the renorm kernels.
    _flashinfer_top_k = LazyImport("flashinfer", "top_k")
else:
    _flashinfer_top_k = None

_FLASHINFER_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def radix_topk(
    scores: torch.Tensor, k: int, sorted: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``k`` largest values of each row of ``scores`` and their int64 ids,
    sorted descending unless ``sorted`` is False.

    FlashInfer's radix select reads each row once and is several times faster
    than ``torch.topk`` on a large vocabulary. It runs in deterministic mode:
    when values tie at the k-th place, which of the tied ids are returned is
    fixed for a given input, but it may differ from ``torch.topk``'s choice.
    Without FlashInfer, or for a tensor that is not on the GPU, this is
    ``torch.topk``. So is any input FlashInfer does not take: it reads 2-D
    fp32/fp16/bf16 rows only, fails on an empty batch and, for ``k`` above the
    row width, pads the result with entries that are not in the row instead of
    raising as ``torch.topk`` does.
    """
    if (
        _flashinfer_top_k is not None
        and scores.is_cuda
        and scores.ndim == 2
        and scores.dtype in _FLASHINFER_DTYPES
        and scores.shape[0] > 0
        and 1 <= k <= scores.shape[1]
    ):
        # FlashInfer only reads dense rows.
        return _flashinfer_top_k(
            scores.contiguous(), k, sorted=sorted, deterministic=True
        )
    return torch.topk(scores, k, dim=-1, sorted=sorted)


__all__ = ["radix_topk"]
