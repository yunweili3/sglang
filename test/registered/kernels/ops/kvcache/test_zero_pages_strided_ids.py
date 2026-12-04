"""``zero_pages`` / ``bind_zero_pages`` must honor the stride of the page-id
tensors. The Triton kernels read the ids with unit stride, so a non-contiguous
view (every other element of a wider tensor, a column of a 2-D table) used to
zero and bind whatever sat between the requested ids, with no error, while the
CPU path indexed the same view correctly.

    python -m pytest test/registered/kernels/ops/kvcache/test_zero_pages_strided_ids.py -v
"""

import unittest

import torch

from sglang.kernels.ops.kvcache.zero_pages import bind_zero_pages, zero_pages
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")

NUM_PAGES = 64
PAGE_BYTES = 4096
PHYSICAL = [3, 7, 11, 20]
VIRTUAL = [40, 41, 42, 43]
DECOY = 63  # sits between the wanted ids in the strided views


def _pool(device):
    raw = torch.arange(NUM_PAGES * PAGE_BYTES, device=device)
    return raw.remainder(251).add(1).to(torch.uint8)


def _zeroed(raw):
    return (
        (raw.view(NUM_PAGES, PAGE_BYTES) == 0).all(dim=1).nonzero().flatten().tolist()
    )


def _views(ids, dtype, device):
    """The same ids as a contiguous tensor, a step-2 slice and a table column."""
    base = torch.tensor(ids, dtype=dtype, device=device)
    decoy = torch.full_like(base, DECOY)
    interleaved = torch.stack([base, decoy], dim=1)
    return {
        "contiguous": base,
        "step2": interleaved.reshape(-1)[::2],
        "column": interleaved[:, 0],
    }


class TestZeroPagesStridedIds(unittest.TestCase):
    def _devices(self):
        return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

    def test_zero_pages(self):
        for device in self._devices():
            for dtype in (torch.int64, torch.int32):
                for name, pages in _views(PHYSICAL, dtype, device).items():
                    with self.subTest(device=device, dtype=dtype, view=name):
                        raw = _pool(device)
                        zero_pages(raw, pages, NUM_PAGES, PAGE_BYTES)
                        self.assertEqual(_zeroed(raw), PHYSICAL)

    def test_bind_zero_pages_given_pages(self):
        for device in self._devices():
            for dtype in (torch.int64, torch.int32):
                physical = _views(PHYSICAL, dtype, device)
                virtual = _views(VIRTUAL, dtype, device)
                for p_name, pages in physical.items():
                    for v_name, v_pages in virtual.items():
                        with self.subTest(
                            device=device, dtype=dtype, pages=p_name, virtual=v_name
                        ):
                            raw = _pool(device)
                            v2p = torch.full((NUM_PAGES,), -1, device=device)
                            p2v = torch.full((NUM_PAGES,), -1, device=device)
                            out = bind_zero_pages(
                                raw,
                                v_pages,
                                v2p,
                                p2v,
                                num_pages=NUM_PAGES,
                                page_bytes=PAGE_BYTES,
                                pages=pages,
                            )
                            self.assertEqual(out.tolist(), PHYSICAL)
                            self.assertEqual(_zeroed(raw), PHYSICAL)
                            self.assertEqual(v2p[VIRTUAL].tolist(), PHYSICAL)
                            self.assertEqual(p2v[PHYSICAL].tolist(), VIRTUAL)
                            self.assertEqual(int((v2p >= 0).sum()), len(VIRTUAL))
                            self.assertEqual(int((p2v >= 0).sum()), len(PHYSICAL))

    def test_bind_zero_pages_frontier_run(self):
        run = list(range(5, 9))
        for device in self._devices():
            for v_name, v_pages in _views(VIRTUAL, torch.int64, device).items():
                with self.subTest(device=device, virtual=v_name):
                    raw = _pool(device)
                    v2p = torch.full((NUM_PAGES,), -1, device=device)
                    p2v = torch.full((NUM_PAGES,), -1, device=device)
                    out = bind_zero_pages(
                        raw,
                        v_pages,
                        v2p,
                        p2v,
                        num_pages=NUM_PAGES,
                        page_bytes=PAGE_BYTES,
                        start_page=run[0],
                    )
                    self.assertEqual(out.tolist(), run)
                    self.assertEqual(_zeroed(raw), run)
                    self.assertEqual(v2p[VIRTUAL].tolist(), run)
                    self.assertEqual(p2v[run].tolist(), VIRTUAL)
                    self.assertEqual(int((v2p >= 0).sum()), len(VIRTUAL))


if __name__ == "__main__":
    unittest.main()
