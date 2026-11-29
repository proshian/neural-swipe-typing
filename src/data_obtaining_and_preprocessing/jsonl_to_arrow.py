"""Converts NeuroSwipe-style JSONL to Arrow IPC."""
import argparse
import array
import json
import logging
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
from tqdm import tqdm


logger = logging.getLogger(__name__)

ARROW_SCHEMA = pa.schema([
    ("x", pa.list_(pa.int16())),
    ("y", pa.list_(pa.int16())),
    ("t", pa.list_(pa.int16())),
    ("word", pa.string()),
    ("grid_name", pa.dictionary(pa.int32(), pa.string())),
])


def convert_jsonl_to_arrow(jsonl_path: str, arrow_path: str,
                           total: int | None = None) -> None:
    """Convert NeuroSwipe-style JSONL to Arrow IPC."""
    xs, ys, ts = (array.array('h') for _ in range(3))
    offsets = array.array('i', [0])
    words: list[str | None] = []
    grid_names: list[str] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, total=total, desc=f"Converting {jsonl_path} to Arrow"):
            data = json.loads(line)
            curve = data['curve']
            xs.extend(curve['x'])
            ys.extend(curve['y'])
            ts.extend(curve['t'])
            offsets.append(len(xs))
            words.append(data.get('word'))
            grid_names.append(curve['grid_name'])

    arrow_offsets = pa.array(np.frombuffer(offsets, dtype=np.int32))
    coordinates = [
        pa.ListArray.from_arrays(
            arrow_offsets, pa.array(np.frombuffer(values, dtype=np.int16)))
        for values in (xs, ys, ts)
    ]
    grid = pa.array(grid_names, pa.string()).dictionary_encode()
    table = pa.Table.from_arrays(
        [*coordinates, pa.array(words, pa.string()), grid], schema=ARROW_SCHEMA)

    tmp_path = arrow_path + ".tmp"
    with pa.OSFile(tmp_path, "wb") as sink:
        with pa.ipc.new_file(sink, ARROW_SCHEMA) as writer:
            writer.write_table(table, max_chunksize=len(table) + 1)
    os.replace(tmp_path, arrow_path)
    logger.info("Wrote %d swipes (%d points) to %s", len(words), len(xs), arrow_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", required=True, help="jsonl dataset")
    parser.add_argument("--output_path", required=True, help="Arrow file to write")
    parser.add_argument("--total", type=int, default=None, help="number of lines (progress bar only)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    convert_jsonl_to_arrow(args.dataset_path, args.output_path, total=args.total)


if __name__ == "__main__":
    main()
