import torch
from torch import Tensor

from ns_tokenizers import KeyboardTokenizer


def key_center(hitbox: dict) -> tuple[float, float]:
    return ((hitbox["left"] + hitbox["right"]) / 2,
            (hitbox["top"] + hitbox["bottom"]) / 2)


def compute_pairwise_distances(points: Tensor, centers: Tensor) -> Tensor:
    """Compute Euclidean distances from each point to every center.

    Parameters
    ----------
    points : Tensor
        Shape (*POINT_DIMS, 2), where POINT_DIMS = (S1, S2, ..., SD).
    centers : Tensor
        Shape (*CENTER_DIMS, K, 2), where K is the number of centers.
        CENTER_DIMS must be broadcastable with POINT_DIMS.

    Returns
    -------
    Tensor
        Euclidean distances of shape (*BROADCAST_DIMS, K), where
        BROADCAST_DIMS is the broadcasted shape of POINT_DIMS and CENTER_DIMS.

    Examples
    --------
    >>> points = torch.rand(100, 32, 2)  # (T, B, 2)
    >>> centers = torch.rand(32, 26, 2)  # (B, K, 2)
    >>> compute_pairwise_distances(points, centers).shape
    torch.Size([100, 32, 26])
    """
    # Broadcast (*CENTER_DIMS, K, 2) and (*POINT_DIMS, 1, 2)
    # to (*BROADCAST_DIMS, K, 2).
    return (centers - points.unsqueeze(-2)).square().sum(dim=-1).sqrt()


class DistanceGetter(torch.nn.Module):
    """Measure distances to key centers on a height-normalized, aspect-ratio-preserving canvas."""

    def __init__(self, grid: dict, tokenizer: KeyboardTokenizer,
                 missing_distance_val: float = float("inf")) -> None:
        super().__init__()
        self.missing_distance_val = missing_distance_val
        # Centers inherit the normalized coordinates of the hitboxes in layouts.json.
        centers, mask = self._compute_centers_and_mask(grid, tokenizer)
        self.register_buffer("centers", centers)
        self.register_buffer("mask", mask)

    def _compute_centers_and_mask(
        self, grid: dict, tokenizer: KeyboardTokenizer
    ) -> tuple[Tensor, Tensor]:
        centers = torch.zeros((len(tokenizer), 2), dtype=torch.float32)
        mask = torch.ones(len(tokenizer), dtype=torch.bool)
        for key in grid["keys"]:
            token = tokenizer.get_token(key["label"])
            x, y = key_center(key["hitbox"])
            centers[token] = torch.tensor((x, y))
            mask[token] = False
        return centers, mask

    def forward(self, coords: Tensor, aspect_ratio: Tensor) -> Tensor:
        """Return one distance per key ID for each normalized point.

        Parameters
        ----------
        coords : Tensor
            Shape (T, 2) for one swipe or (T, B, 2) for a batch, where T
            is the number of points and B is the batch size.
        aspect_ratio : Tensor
            Width divided by height, as a scalar with shape () for one
            swipe or a vector with shape (B,) for a batch.

        Returns
        -------
        Tensor
            Shape (T, K) or (T, B, K), where K is the number of key IDs.
        """
        # Rescale coordinates to a canvas of width aspect_ratio and height 1.
        scale = torch.stack((aspect_ratio, torch.ones_like(aspect_ratio)), dim=-1)
        # Broadcast (T, B, 2) and (B, 2) to (T, B, 2).
        points = coords.float() * scale
        # Broadcast (K, 2) and (B, 1, 2) to (B, K, 2).
        centers = self.centers * scale.unsqueeze(-2)
        distances = compute_pairwise_distances(points, centers)
        return distances.masked_fill(self.mask, self.missing_distance_val)
