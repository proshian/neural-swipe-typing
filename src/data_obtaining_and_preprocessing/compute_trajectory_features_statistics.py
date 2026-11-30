import argparse
import json
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

from arrow_dataset import ArrowSwipeDataset, identity_function as identity_collate
from feature_extraction.swipe_feature_extractors import TrajectoryFeatureExtractor
from feature_extraction.normalizers import identity_function

STAT_KEYS = ["dt", "velocity_x", "velocity_y", "acceleration_x", "acceleration_y"]


class OnlineMeanStd:
    """
    Online mean and standard deviation calculator.

    Given a tensor updates the mean and variance using parallel
    algorithm (a generalization of Welford's algorithm).
    """
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0  # Sum of squared differences from the mean

    def update(self, x: torch.Tensor):
        x = x.flatten().double()
        m = x.numel()
        if m == 0:
            return

        mean_batch = x.mean().item()
        M2_batch = ((x - mean_batch)**2).sum().item()

        if self.n == 0:
            self.n = m
            self.mean = mean_batch
            self.M2 = M2_batch
        else:
            delta = mean_batch - self.mean
            new_n = self.n + m
            self.mean = (self.n * self.mean + m * mean_batch) / new_n
            self.M2 += M2_batch + (delta ** 2) * (self.n * m) / new_n
            self.n = new_n

    def get_statistics(self):
        variance = self.M2 / (self.n) if self.n > 1 else 0.0
        return {"mean": self.mean, "std": variance ** 0.5}



def make_trajectory_extractor():
    return TrajectoryFeatureExtractor(
        include_dt=True,
        include_velocities=True,
        include_accelerations=True,
        x_normalizer = identity_function,
        y_normalizer = identity_function,
        dt_normalizer = identity_function,
        velocity_x_normalizer = identity_function,
        velocity_y_normalizer = identity_function,
        acceleration_x_normalizer = identity_function,
        acceleration_y_normalizer = identity_function
    )


@torch.no_grad()
def compute_statistics(arrow_path, output_json, num_workers, batch_size) -> None:
    feature_extractor = make_trajectory_extractor()
    stats = {key: OnlineMeanStd() for key in STAT_KEYS}
    dataset = ArrowSwipeDataset(arrow_path)
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                            collate_fn=identity_collate)
    for batch in tqdm(dataloader, desc="Computing statistics"):
        lengths = batch["lengths"]
        x, y, t = batch["xyt"].float().transpose(1, 2).unbind(0)
        features, = feature_extractor(x, y, t, lengths)
        positions = torch.arange(x.size(0))[:, None]
        # dt needs a previous point. Central differences also need a next point.
        valid_dt = (positions > 0) & (positions < lengths)
        interior = (positions > 0) & (positions < lengths - 1)
        stats["dt"].update(features[..., 2][valid_dt])
        for key, values in zip(STAT_KEYS[1:], features[..., 3:][interior].unbind(-1)):
            stats[key].update(values)

    output = {k: stats[k].get_statistics() for k in STAT_KEYS}
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data_path", required=True, help="Arrow IPC input")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=300)
    args = parser.parse_args()

    compute_statistics(
        args.train_data_path,
        args.output_json,
        args.num_workers,
        args.batch_size,
    )


if __name__ == "__main__":
    main()
