from collections.abc import Callable

import torch
import torch.nn as nn
from torch import Tensor

from .distance_getter import DistanceGetter
from ns_tokenizers import KeyboardTokenizer


class KeyWeightsGetter(nn.Module):
    def __init__(self,
                 grid: dict,
                 tokenizer: KeyboardTokenizer,
                 weights_function: Callable,
                 missing_value_weight: float = 0.0,
                ) -> None:
        super().__init__()
        self.distance_getter = DistanceGetter(grid, tokenizer)
        boxes = [key["hitbox"] for key in grid["keys"]]
        self.register_buffer("key_widths", torch.tensor([box["right"] - box["left"] for box in boxes]))
        self.register_buffer("key_heights", torch.tensor([box["bottom"] - box["top"] for box in boxes]))
        self.register_buffer("present_ids", (~self.distance_getter.mask).nonzero().flatten())
        self.missing_value_weight = missing_value_weight
        self.weights_function = weights_function

    def forward(self, coords: Tensor, aspect_ratio: Tensor) -> Tensor:
        distances = self.distance_getter(coords, aspect_ratio)
        present_distances = distances.index_select(-1, self.present_ids)
        diagonals = torch.hypot(self.key_widths * aspect_ratio.unsqueeze(-1), self.key_heights)
        half_key_diag = diagonals.mean(dim=-1, keepdim=True) / 2
        present_distances_scaled = present_distances / half_key_diag
        present_weights = self.weights_function(present_distances_scaled)
        weights = torch.full_like(distances, self.missing_value_weight)
        return weights.index_copy_(-1, self.present_ids, present_weights)
