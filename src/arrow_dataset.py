"""
Arrow-backed swipe dataset with feature extraction on the GPU.

The file is memory-mapped, so loading takes seconds, the data is not copied
into Python objects, and DataLoader worker processes share the same pages.
A batch is gathered with numpy straight from the Arrow buffers
(`ArrowSwipeDataset.__getitems__`): raw int16 trajectories padded with their
last point, lengths and token ids. `BatchFeatureBuilder` computes features
for the whole padded batch on the GPU.
"""
import logging
from collections.abc import Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from torch import Tensor
from torch.utils.data import Dataset

from feature_extraction.swipe_feature_extractors import SwipeFeatureExtractor
from ns_tokenizers import CharLevelTokenizerv2


logger = logging.getLogger(__name__)


class ArrowSwipeDataset(Dataset):
    """
    Memory-mapped Arrow swipe dataset that returns whole batches of raw data.

    Important
    ---------
    Use a DataLoader with automatic batching and ``collate_fn=identity_function``.
    PyTorch documents ``__getitems__`` as returning a list of samples. Here it
    returns an already-collated batch to avoid splitting and restacking it.

    PyTorch's TensorDict docs show the same pattern with an identity collator.
    https://docs.pytorch.org/tensordict/main/data_loading.html
    """
    def __init__(self, arrow_path: str, word_tokenizer: CharLevelTokenizerv2 | None = None,
                 grid_name: str | None = None) -> None:
        """
        word_tokenizer: omit when only raw coordinates are needed.
        grid_name: keep only swipes of this keyboard grid (None keeps all).
        """
        self.arrow_path = arrow_path
        self._init_arrow()
        grids = self._table.column("grid_name").chunk(0)
        if grid_name is None:
            self.indices = np.arange(len(grids))
        else:
            codes = grids.indices.to_numpy(zero_copy_only=False)
            names = grids.dictionary.to_pylist()
            if grid_name not in names:
                raise ValueError(f"grid {grid_name!r} not in {arrow_path} (grids: {names})")
            self.indices = np.flatnonzero(codes == names.index(grid_name))

        self.word_ids = None
        if word_tokenizer is None:
            return

        # Tokenize each distinct word once.
        word_col = self._table.column("word").chunk(0)
        if word_col.null_count > 0:
            raise ValueError(f"{arrow_path}: {word_col.null_count} swipes have no target word")
        encoded = pc.dictionary_encode(word_col)
        self.word_ids = encoded.indices.to_numpy(zero_copy_only=False).astype(np.int64)
        token_seqs = [word_tokenizer.encode(w) for w in encoded.dictionary.to_pylist()]
        max_len = max(map(len, token_seqs), default=0)
        pad_idx = word_tokenizer.char_to_idx['<pad>']
        table = np.full((len(token_seqs), max_len), pad_idx, dtype=np.int64)
        for i, seq in enumerate(token_seqs):
            table[i, :len(seq)] = seq
        self.token_table = table
        self.token_lengths = np.array([len(s) for s in token_seqs], dtype=np.int64)
        logger.info("Arrow dataset %s: %d swipes (grid %s), %d distinct words",
                    arrow_path, len(self.indices), grid_name, len(token_seqs))

    def _init_arrow(self) -> None:
        with pa.memory_map(self.arrow_path, "r") as source:
            self._table = pa.ipc.open_file(source).read_all()
        if not all(name in self._table.column_names for name in ("x", "y", "t")):
            raise ValueError(f"{self.arrow_path}: expected separate x, y, t columns")
        columns = [self._table.column(name) for name in ("x", "y", "t")]
        for column in columns:
            if column.num_chunks != 1:
                raise ValueError(f"{self.arrow_path}: expected one record batch, got {column.num_chunks}")
        coordinates = [column.chunk(0) for column in columns]
        # Zero-copy views of the Arrow buffers (read-only, backed by the mmap).
        self.offsets = coordinates[0].offsets.to_numpy()
        self.coordinates = tuple(column.values.to_numpy() for column in coordinates)
        self.lengths = np.diff(self.offsets)

    # Exclude Arrow-related attributes when pickling and reconstruct them
    # when unpickling, particularly to avoid data duplication in DataLoader
    # workers started with spawn or forkserver.
    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        for key in ("_table", "offsets", "coordinates", "lengths"):
            del state[key]
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._init_arrow()

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        return self.__getitems__([idx])

    def __getitems__(self, idxs: Sequence[int]) -> dict[str, Tensor]:
        """
        Returns a raw batch:
            xyt:     int16 (3, batch_size, max_len), padded with each swipe's last point
            lengths: int64 (batch_size,)
            tokens:  int64 (batch_size, max_word_len), present with a word tokenizer
        """
        rows = self.indices[np.asarray(idxs, dtype=np.int64)]
        lengths = self.lengths[rows]
        max_len = int(lengths.max())

        # Point indices within each swipe (batch_size, max_len).
        # Pad shorter swipes by repeating their last valid index.
        positions = np.minimum(
            np.arange(max_len)[None, :],
            lengths[:, None] - 1,
        )

        # Convert to indices in the flat coordinate arrays by adding each swipe's starting offset.
        positions += self.offsets[rows][:, None]

        xyt = np.empty((3, len(rows), max_len), dtype=np.int16)
        for values, out in zip(self.coordinates, xyt):
            # Use mode="clip" to avoid the mandatory output buffering of mode="raise".
            # https://numpy.org/doc/stable/reference/generated/numpy.take.html
            np.take(values, positions, out=out, mode="clip")
        
        batch = {"xyt": torch.from_numpy(xyt), "lengths": torch.from_numpy(lengths)}
        if self.word_ids is not None:
            word_ids = self.word_ids[rows]
            max_word_len = int(self.token_lengths[word_ids].max())
            batch["tokens"] = torch.from_numpy(self.token_table[word_ids, :max_word_len])
        return batch


def identity_function(batch):
    return batch


class BatchFeatureBuilder:
    """
    Builds model inputs and decoder targets from a raw batch on the target device.

    Returns
    -------
    tuple
        ((encoder_inputs, decoder_in, swipe_pad_mask, word_pad_mask), decoder_out)
        Encoder features and decoder sequences are sequence-first. Padding
        masks are batch-first, and padded encoder features are zero.
    """
    def __init__(self, feature_extractor: SwipeFeatureExtractor,
                 word_pad_idx: int, eos_idx: int) -> None:
        self.feature_extractor = feature_extractor
        self.word_pad_idx = word_pad_idx
        self.eos_idx = eos_idx
        self._device = None

    @torch.no_grad()
    def __call__(self, batch: dict[str, Tensor]) -> tuple[tuple, Tensor]:
        xyt, lengths, tokens = batch["xyt"], batch["lengths"], batch["tokens"]
        if self._device != xyt.device:
            self.feature_extractor.to(xyt.device)
            self._device = xyt.device
        _, batch_size, max_len = xyt.shape
        x, y, t = xyt.float().transpose(1, 2).unbind(0)  # each (max_len, batch_size)

        features = self.feature_extractor(x, y, t, lengths)
        # Compare point indices (0, ..., max_len - 1) with each swipe's length
        # via broadcasting. As a result, True marks padded positions.
        pad_positions = (torch.arange(max_len, device=xyt.device)[:, None]
                         >= lengths[None, :])  # (max_len, batch_size)
        # Redundant for the current encoders, which handle padding themselves.
        # Keep zero padding to match the original collator. This assumes every
        # feature tensor has shape (seq_len, batch_size, ...).
        features = [
            f.masked_fill(pad_positions[..., *([None] * (f.ndim - 2))], 0)
            for f in features]

        # Decoder inputs contain <sos> followed by the word and padding.
        # Decoder targets contain the word followed by <eos> and padding.
        # Every token after <eos> is expected to already equal word_pad_idx.
        decoder_in = tokens[:, :-1].masked_fill(tokens[:, :-1] == self.eos_idx, self.word_pad_idx)
        decoder_out = tokens[:, 1:]
        word_pad_mask = decoder_in == self.word_pad_idx         # (batch_size, word_len - 1)
        swipe_pad_mask = pad_positions.T                         # (batch_size, max_len)
        return (features, decoder_in.T, swipe_pad_mask, word_pad_mask), decoder_out.T
