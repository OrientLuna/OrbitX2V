"""CPU unit tests for Package E streamer close lifecycle release & idempotency."""

from __future__ import annotations

import gc
import sys
import weakref
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orbit_x2v.dense.streaming import FixedSlotBlockStreamer  # noqa: E402


class _TinyStreamDM(nn.Module):
    def __init__(self, n_blocks: int = 4, dim: int = 16) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h)
        return h


def test_pkgE_streamer_close_releases_strong_dm_refs_and_is_idempotent() -> None:
    dm = _TinyStreamDM(n_blocks=4, dim=16).eval()
    dm_ref = weakref.ref(dm)

    streamer = FixedSlotBlockStreamer(dm, keep_gpu_blocks=1, device="cpu", pin_host=False)
    # Keep the `streamer` binding alive on purpose to prove close() drops all strong dm/block/spec refs
    streamer.close()
    streamer.close()  # must be safe & idempotent

    assert streamer._closed is True
    assert streamer.dm is None
    assert streamer._blocks == []
    assert streamer._adapter is None

    del dm
    gc.collect()
    assert dm_ref() is None
