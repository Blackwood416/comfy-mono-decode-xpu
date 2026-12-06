# SPDX-License-Identifier: Apache-2.0
"""Compact regular-Hadamard post against the original full-matrix route."""
import pytest
import torch
import torch.nn.functional as F

from conftest import bits_equal
from test_w4a8_linear import random_w4


@pytest.mark.parametrize("tiled", [False, True])
def test_compact_hadamard_post_matches_full(C, tiled):
    pytest.importorskip("comfy_kitchen")
    from comfy_kitchen.tensor.int8_utils import _build_hadamard
    from comfy_mono_decode_xpu.tiles import tile_major

    g = torch.Generator(device="cpu").manual_seed(17)
    h = _build_hadamard(256, device="xpu", dtype=torch.bfloat16).contiguous()
    from comfy_mono_decode_xpu.layer import _compact_post_h
    compact = _compact_post_h(h)
    assert compact is not None  # Kitchen's matrix has the regular structure the compact route needs
    bf = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).xpu()
    silu, sig = F.silu(bf).contiguous(), torch.sigmoid(bf).contiguous()
    def prep(n, k, cb=None):
        q, s, c, c0 = random_w4(n, k, g)
        if tiled:
            q = tile_major(q, 16)
            s = tile_major(s, 16)
        return (q, s, c, c0 if cb is None else cb)
    out = prep(4096, 4096)
    mats = [prep(n, k, out[3]) for n, k in
            [(12288, 4096), (12288, 4096), (4096, 12288)]]
    args = [t for q, s, c, cb in mats for t in (q, s, c, cb)]
    norm = torch.ones(4096, device="xpu", dtype=torch.bfloat16)
    for rows in (1, 3, 8):
        x = torch.randn(rows, 4096, generator=g).to(torch.bfloat16).xpu()
        y = torch.randn(rows, 4096, generator=g).to(torch.bfloat16).xpu()
        reference, actual = x.clone(), x.clone()
        C.layer_post(reference, y, None, sig, *out, norm, 1e-6, h, silu, *args, 0, 6, tiled)
        C.layer_post_h16(actual, y, None, sig, *out, norm, 1e-6, compact, silu, *args, 0, 6, tiled)
        assert bits_equal(actual, reference), (tiled, rows)
        if tiled:
            # Also verify tiled layout matches row-major bit-for-bit on the same weights
            row_out = (out[0].view(4096 // 16, 4096 // 32, 16, 16).permute(0, 2, 1, 3).contiguous().view(4096, 2048),
                       out[1].view(4096 // 16, 4096 // 256, 16, 16).permute(0, 2, 1, 3).contiguous().view(4096, 256),
                       out[2], out[3])
            row_mats = []
            for (q, s, c, cb), (n, k) in zip(mats, [(12288, 4096), (12288, 4096), (4096, 12288)]):
                rq = q.view(n // 16, k // 32, 16, 16).permute(0, 2, 1, 3).contiguous().view(n, k // 2)
                rs = s.view(n // 16, k // 256, 16, 16).permute(0, 2, 1, 3).contiguous().view(n, k // 16)
                row_mats.extend((rq, rs, c, cb))
            row_ref = x.clone()
            C.layer_post_h16(row_ref, y, None, sig, *row_out, norm, 1e-6, compact, silu, *row_mats, 0, 6, False)
            assert bits_equal(actual, row_ref), ("tiled_vs_row", rows)


def test_compact_hadamard_needs_the_regular_structure(C):
    pytest.importorskip("comfy_kitchen")
    from comfy_kitchen.tensor.int8_utils import _build_hadamard
    from comfy_mono_decode_xpu.layer import _compact_post_h

    h = _build_hadamard(256, device="xpu", dtype=torch.bfloat16).contiguous()
    compact = _compact_post_h(h)
    assert compact is not None and compact.shape == (2, 16, 16)
    assert bits_equal(compact[1], -compact[0])
    # Sylvester H256 (another valid Hadamard), one flipped sign, a wrong shape: the full-matrix route
    sylvester = torch.ones(1, 1)
    for _ in range(8):
        sylvester = torch.cat((torch.cat((sylvester, sylvester), 1), torch.cat((sylvester, -sylvester), 1)), 0)
    assert _compact_post_h((sylvester / 16).to(torch.bfloat16).xpu()) is None
    flipped = h.clone()
    flipped[37, 200] = -flipped[37, 200]
    assert _compact_post_h(flipped) is None
    assert _compact_post_h(h[:128, :128].contiguous()) is None
