"""Shuffling order of the training data, independent of the number of DataLoader workers.

The thesis runs shuffled with ``DataLoader(shuffle=True, generator=g)`` and
persistent workers. That loader draws one seed from ``g`` when it starts its
workers, and per epoch two permutations: ``RandomSampler`` uses the first and
discards the second (it takes ``num_samples % n`` = 0 elements of it). Without
workers the loader draws a new seed in every epoch, so the order changes from
the second epoch on. This sampler draws exactly like the loader with workers, for
any number of workers, and its state can be saved to resume a run.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch.utils.data import Sampler

from gfm_agb.training.seed import make_generator


class ShuffleSampler(Sampler[int]):
    def __init__(self, n: int, seed: int):
        self.n = n
        self.generator = make_generator(seed)
        self.started = False

    def __len__(self) -> int:
        return self.n

    def __iter__(self) -> Iterator[int]:
        if not self.started:
            torch.empty((), dtype=torch.int64).random_(generator=self.generator)
            self.started = True
        order = torch.randperm(self.n, generator=self.generator).tolist()
        torch.randperm(self.n, generator=self.generator)
        yield from order

    def state_dict(self) -> dict:
        return {"generator": self.generator.get_state(), "started": self.started}

    def load_state_dict(self, state: dict) -> None:
        self.generator.set_state(state["generator"])
        self.started = state["started"]
