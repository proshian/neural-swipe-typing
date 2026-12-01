"""Convert Yandex Cup swipes to Arrow IPC in normalized letter-key coordinates."""
import argparse
import array
import json
import logging
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
from tqdm import tqdm

from .compute_key_bounding_box import compute_bounding_box


logger = logging.getLogger(__name__)

ARROW_SCHEMA = pa.schema([
    ("x", pa.list_(pa.float32())),
    ("y", pa.list_(pa.float32())),
    ("t", pa.list_(pa.int32())),
    ("word", pa.string()),
    ("layout_name", pa.dictionary(pa.int32(), pa.string())),
    ("width", pa.float32()),
    ("height", pa.float32()),
])


def compute_letter_key_bounds(grids: dict) -> dict[str, dict[str, float]]:
    grid_name_to_bounds = {}
    for grid_name, grid in grids.items():
        # Skip action keys (no label) and punctuation (non-alphabetic labels).
        letters = {
            key["label"] for key in grid["keys"]
            if "label" in key and key["label"].isalpha()
        }
        box = compute_bounding_box(grid, letters)
        grid_name_to_bounds[grid_name] = {
            "x_min": box["x_min"],
            "y_min": box["y_min"],
            "width": box["x_max"] - box["x_min"],
            "height": box["y_max"] - box["y_min"],
        }
    return grid_name_to_bounds


def convert_jsonl_to_arrow(jsonl_path: str,
                           arrow_path: str,
                           raw_grids_path: Path,
                           total: int | None = None) -> None:
    with raw_grids_path.open(encoding="utf-8") as file:
        grid_name_to_bounds = compute_letter_key_bounds(json.load(file))

    xs, ys = array.array('f'), array.array('f')
    ts = array.array('i')
    offsets = array.array('i', [0])
    words: list[str | None] = []
    grid_names: list[str] = []
    widths, heights = array.array('f'), array.array('f')

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, total=total, desc=f"Converting {jsonl_path} to Arrow"):
            data = json.loads(line)
            curve = data['curve']
            grid_name = curve['grid_name']
            bounds = grid_name_to_bounds[grid_name]

            x = (np.asarray(curve['x'], dtype=np.float32) - bounds["x_min"]) / bounds["width"]
            y = (np.asarray(curve['y'], dtype=np.float32) - bounds["y_min"]) / bounds["height"]

            xs.extend(x.tolist())
            ys.extend(y.tolist())
            ts.extend(curve['t'])
            offsets.append(len(xs))
            words.append(data.get('word'))
            grid_names.append(grid_name)
            widths.append(bounds["width"])
            heights.append(bounds["height"])
    
    coords_dict = {"x": xs, "y": ys, "t": ts}
    write_arrow(arrow_path, coords_dict, offsets, words,
                grid_names, widths, heights)


def write_arrow(arrow_path, coords_dict: dict[str, array.array],
                offsets, words, layout_names, widths, heights) -> None:
    arrow_offsets = pa.array(np.asarray(offsets), type=pa.int32())
    coordinates = [
        pa.ListArray.from_arrays(
            arrow_offsets,
            pa.array(
                np.asarray(coords_dict[name]),
                type=ARROW_SCHEMA.field(name).type.value_type
            )
        )
        for name in ("x", "y", "t")
    ]
    layouts = pa.array(layout_names, pa.string()).dictionary_encode()
    batch = pa.RecordBatch.from_arrays(
        [
            *coordinates,
            pa.array(words, pa.string()),
            layouts,
            pa.array(widths),
            pa.array(heights),
        ],
        schema=ARROW_SCHEMA,
    )

    tmp_path = arrow_path + ".tmp"
    with pa.OSFile(tmp_path, "wb") as sink:
        with pa.ipc.new_file(sink, ARROW_SCHEMA) as writer:
            writer.write_batch(batch)
    os.replace(tmp_path, arrow_path)
    logger.info("Wrote %d swipes (%d points) to %s", len(words), offsets[-1], arrow_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", required=True, help="jsonl dataset")
    parser.add_argument("--output_path", required=True, help="Arrow file to write")
    parser.add_argument("--raw_grids_path", type=Path, required=True, help="original Yandex grids in pixels")
    parser.add_argument("--total", type=int, default=None, help="number of lines (progress bar only)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    convert_jsonl_to_arrow(args.dataset_path, args.output_path, args.raw_grids_path, total=args.total)


if __name__ == "__main__":
    main()
