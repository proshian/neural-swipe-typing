import sys; import os; sys.path.insert(1, os.path.join(os.path.dirname(__file__), "..", "src"))


from collections.abc import Collection
from copy import deepcopy
import json
import os
from pathlib import Path
from typing import List
import logging

import torch
from lightning import LightningDataModule, Trainer
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch import seed_everything
from torch.utils.data import DataLoader
from lightning.pytorch import loggers as pl_loggers
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from arrow_dataset import ArrowSwipeDataset, BatchFeatureBuilder, identity_function
from ns_tokenizers import CharLevelTokenizer, KeyboardTokenizer
from feature_extraction.swipe_feature_extractor_factory import swipe_feature_extractor_factory
from feature_extraction.swipe_feature_extractors import MultiFeatureExtractor, TrajectoryFeatureExtractor
from pl_module import LitNeuroswipeModel
from train_utils import CrossEntropyLossWithReshape
from model import get_model_from_configs
from utils.run_capture import (
    METADATA_FILENAME,
    append_resume_record,
    collect_run_state,
    save_initial_run_state,
)


logger = logging.getLogger(__name__)

# Those keys are verbose. We omit them. It's supposed that other keys
# Let us identify the run, and find the original run dir of a checkpoint
# and we can find those keys in the original run dir.
DEFAULT_CHECKPOINT_METADATA_IGNORED_KEY_PATHS = frozenset({
    ("git", "status_porcelain"),
    ("git", "skipped_untracked_files"),
})


def get_config_derived_name(cfg: DictConfig) -> str:
    """
    Generate experiment name from resolved config's type fields and CLI overrides.

    Uses the 'type' field from each component config to build a descriptive name,
    then appends any CLI overrides for full reproducibility visibility.

    Example output:
    trajectory+nearest_key__traj_and_nearest__conformer__transformer_v1__encoder.params.dropout=0.2
    """
    encoder_name = cfg.encoder.type
    decoder_name = cfg.decoder.type
    spe_name = cfg.swipe_point_embedder.type.replace("separate_", "")

    feature_extractor_types = [fe.type for fe in cfg.feature_extractor]
    fe_name = "+".join(feature_extractor_types)

    base_name = f"{fe_name}__{spe_name}__{encoder_name}__{decoder_name}"

    # Get CLI overrides from Hydra and append them to the name
    overrides = HydraConfig.get().overrides.task
    if overrides:
        OVERRIDES_TO_EXCLUDE_FROM_NAME = tuple(["experiment_name_suffix"])
        filtered_overrides = [o for o in overrides if not o.startswith(OVERRIDES_TO_EXCLUDE_FROM_NAME)]
        if filtered_overrides:
            # Sort for consistent ordering
            overrides_str = "__".join(sorted(filtered_overrides))
            return f"{base_name}__{overrides_str}"

    return base_name


def _setup_logging(logging_level: str = "INFO") -> None:
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(level=getattr(logging, logging_level))


def read_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj


def resolve_path(path: str, original_cwd: str) -> str:
    if Path(path).is_absolute():
        return path
    return str(Path(original_cwd) / path)


def get_n_traj_feats(feature_extractor: MultiFeatureExtractor) -> int:
    # ! Note: There is an alternative to just call traj_feat_extractor
    # on sample data and return the shape of the output.
    traj_feat_extractor = None
    for feature_extractor_component in feature_extractor.extractors:
        if isinstance(feature_extractor_component, TrajectoryFeatureExtractor):
            traj_feat_extractor = feature_extractor_component
            break
    if traj_feat_extractor is None:
        return 0
    N_COORD_FEATS = 2  # x and y
    n_traj_feats = (N_COORD_FEATS
                    + traj_feat_extractor.include_dt
                    + 2*traj_feat_extractor.include_velocities
                    + 2*traj_feat_extractor.include_accelerations)
    return n_traj_feats


def validate_d_model(
    d_model_config: int,
    feature_extractor: MultiFeatureExtractor,
    input_embedding_config: dict
) -> None:
    """
    Validate d_model consistency across configs.

    Arguments:
    ----------
    d_model_config: int
        The d_model value specified in the training configuration
    feature_extractor: MultiFeatureExtractor
        Feature extractor used to compute trajectory features count
    input_embedding_config: dict
        Swipe point embedder configuration containing key_emb_size

    Raises:
    -------
    ValueError
        If d_model is not specified in config or doesn't match expected value
    """
    # Compute expected d_model from feature extractor and swipe point embedder configs
    n_coord_feats = get_n_traj_feats(feature_extractor)
    key_emb_size = input_embedding_config["params"]["key_emb_size"]
    expected_d_model = n_coord_feats + key_emb_size

    if d_model_config != expected_d_model:
        raise ValueError(
            f"d_model mismatch: config specifies d_model={d_model_config}, "
            f"but feature extractor and swipe point embedder produce "
            f"{n_coord_feats} (trajectory) + {key_emb_size} (key embedding) = {expected_d_model}"
        )
    logger.info(f"d_model={d_model_config} (trajectory feats: {n_coord_feats}, key_emb_size: {key_emb_size})")


def create_lr_scheduler_ctor(scheduler_type: str, scheduler_params: dict):
    def get_lr_scheduler(optimizer):
        if scheduler_type == "ReduceLROnPlateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, **scheduler_params)
        else:
            raise ValueError(f"Unknown lr_scheduler type: {scheduler_type}")
    return get_lr_scheduler


def create_optimizer_ctor(optimizer_type: str, optimizer_kwargs: dict, no_decay_keys: List[str] | None = None):
    """
    Create optimizer constructor with configurable weight decay exclusion.
    """
    weight_decay = optimizer_kwargs.get("weight_decay", 0.0)

    if weight_decay > 0 and no_decay_keys is None:
        raise ValueError(
            "no_decay_keys must be explicitly set when weight_decay > 0. "
            "Use [] to apply weight decay to all parameters, or specify parameter name substrings "
            "to exclude (examples: `['bias', 'LayerNorm.weight', 'norm.weight']`, `[]`)."
        )

    if no_decay_keys is None:
        no_decay_keys = []

    def get_optimizer(model_named_parameters):
        decay_params = []
        no_decay_params = []

        for name, param in model_named_parameters:
            if any(nd_key in name for nd_key in no_decay_keys):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optimizer_grouped_parameters = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

        optimizer_kwargs_without_weight_decay = {
            k: v for k, v in optimizer_kwargs.items() if k != "weight_decay"
        }

        optimizer_classes = {
            "Adam": torch.optim.Adam,
            "AdamW": torch.optim.AdamW,
            "SGD": torch.optim.SGD
        }

        if optimizer_type not in optimizer_classes:
            raise ValueError(
                f"Unknown optimizer type: {optimizer_type}. "
                f"Supported types: {list(optimizer_classes.keys())}"
            )

        optimizer_class = optimizer_classes[optimizer_type]
        return optimizer_class(optimizer_grouped_parameters, **optimizer_kwargs_without_weight_decay)

    return get_optimizer


class RunMetadataCallback(Callback):
    """Embed the launch metadata in every checkpoint, so one separated from its
    run directory still records what produced it. Read back with:

        torch.load(ckpt, map_location="cpu", weights_only=False)["run_metadata"]

    ignored_key_paths lists nested keys to drop from the copy, defaulting to the
    bulky Git status and skipped-untracked-file listings.
    """

    def __init__(self, metadata: dict,
                 ignored_key_paths: Collection[tuple[str, ...]] | None = None) -> None:
        if ignored_key_paths is None:
            ignored_key_paths = DEFAULT_CHECKPOINT_METADATA_IGNORED_KEY_PATHS

        self.run_metadata = deepcopy(metadata)
        for path in ignored_key_paths:
            parent = self.run_metadata
            for key in path[:-1]:
                parent = parent[key]
            parent.pop(path[-1])

    def on_save_checkpoint(self, trainer, pl_module, checkpoint) -> None:
        checkpoint["run_metadata"] = self.run_metadata


class _UniqueCheckpoint(ModelCheckpoint):
    """``ModelCheckpoint`` whose ``state_key`` won't collide with a sibling's.

    Lightning rejects two same-type stateful callbacks sharing a ``state_key``,
    and ``ModelCheckpoint`` derives it from monitoring/scheduling args only — so
    two unmonitored checkpoints collide. The subclass qualname makes it unique.
    """


class GpuFeaturesDataModule(LightningDataModule):
    """Wraps the Arrow loaders; features are computed on the device after the batch transfer."""
    def __init__(self, train_loader: DataLoader, val_loader: DataLoader,
                 batch_feature_builder: BatchFeatureBuilder) -> None:
        super().__init__()
        self._train_loader = train_loader
        self._val_loader = val_loader
        self.batch_feature_builder = batch_feature_builder

    def train_dataloader(self) -> DataLoader:
        return self._train_loader

    def val_dataloader(self) -> DataLoader:
        return self._val_loader

    def on_after_batch_transfer(self, batch, dataloader_idx: int):
        return self.batch_feature_builder(batch)


def get_dataloaders(cfg: DictConfig, original_cwd: str,
                    word_tokenizer: CharLevelTokenizer) -> tuple[DataLoader, DataLoader]:
    """Loaders of raw trajectory batches from the memory-mapped Arrow datasets."""
    num_workers = cfg.dataloader_num_workers
    loaders = []
    for split, batch_size, shuffle in (("train", cfg.train_batch_size, True),
                                       ("val", cfg.val_batch_size, False)):
        arrow_path = resolve_path(cfg.dataset_paths[split], original_cwd)
        if not Path(arrow_path).exists():
            raise FileNotFoundError(f"{split} dataset {arrow_path} not found.")
        dataset = ArrowSwipeDataset(arrow_path, word_tokenizer, grid_name=cfg.grid_name)
        loaders.append(DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle,
            num_workers=num_workers, persistent_workers=num_workers > 0,
            pin_memory=True, collate_fn=identity_function))
    return loaders[0], loaders[1]


def get_callbacks(run_dir: str, experiment_name: str, early_stopping_config: dict,
                  run_metadata: dict) -> List[Callback]:
    # Sanitize experiment name for filename (replace / with --)
    ckpt_name = experiment_name.replace('/', '--')
    ckpt_filename = f'{ckpt_name}-{{epoch}}-{{val_loss:.4f}}-{{val_word_level_accuracy:.4f}}'

    checkpoint_dir = os.path.join(run_dir, 'checkpoints')

    model_checkpoint_top = ModelCheckpoint(
        monitor='val_loss', mode='min', save_top_k=10,
        dirpath=os.path.join(checkpoint_dir, 'top_10'), filename=ckpt_filename)

    model_checkpoint_on_epoch_end = ModelCheckpoint(
        save_on_train_epoch_end=True, dirpath=os.path.join(checkpoint_dir, 'epoch_end'),
        save_top_k=-1,
        filename=ckpt_filename)

    # Resume point, refreshed every validation.
    model_checkpoint_last = _UniqueCheckpoint(
        dirpath=checkpoint_dir, save_top_k=0, save_last=True)

    callbacks = [
        model_checkpoint_top,
        model_checkpoint_on_epoch_end,
        model_checkpoint_last,
        RunMetadataCallback(run_metadata),
    ]

    if early_stopping_config["enabled"]:
        early_stopping_cb = EarlyStopping(
            monitor='val_loss', mode='min',
            patience=early_stopping_config["patience"])
        callbacks.append(early_stopping_cb)

    return callbacks


def find_run_dir(checkpoint_path: Path) -> Path | None:
    """Returns run directory a checkpoint belongs to, or None if it is outside the layout.

    Searches the ancestors for the one holding checkpoints/, since the depth
    varies: checkpoints/last.ckpt but checkpoints/top_10/<name>.ckpt.
    """
    for parent in checkpoint_path.parents:
        if parent.name == 'checkpoints':
            return parent.parent
    return None


def get_resume_run_dir(path_to_continue_checkpoint: str | None,
                       original_cwd: str) -> Path | None:
    """Run directory to resume into, or None for a fresh launch."""
    if path_to_continue_checkpoint is None:
        return None
    run_dir = find_run_dir(Path(resolve_path(path_to_continue_checkpoint, original_cwd)))
    if run_dir is None:
        raise ValueError(
            f"Cannot resume: {path_to_continue_checkpoint} is not inside a "
            f"run directory (.../version_N/checkpoints/...).")
    logger.info("Resuming run %s", run_dir)
    return run_dir


def get_experiment_name(cfg: DictConfig, resume_run_dir: Path | None) -> str:
    if resume_run_dir is not None:
        with open(resume_run_dir / "config.json", encoding="utf-8") as f:
            return json.load(f)["experiment_name"]
    name = (cfg.experiment_name if cfg.experiment_name is not None
            else get_config_derived_name(cfg))
    if cfg.experiment_name_suffix:
        name = f"{name}__{cfg.experiment_name_suffix}"
    return name


@hydra.main(version_base=None, config_path="../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    original_cwd = hydra.utils.get_original_cwd()

    logging_level = cfg.get("logging_level", "INFO")
    _setup_logging(logging_level)

    # Print the resolved config
    logger.info(f"Resolved config (before programmatic modifications):\n{OmegaConf.to_yaml(cfg)}")

    # Convert Hydra configs to dicts for factory functions
    encoder_config = OmegaConf.to_container(cfg.encoder, resolve=True)
    decoder_config = OmegaConf.to_container(cfg.decoder, resolve=True)
    swipe_point_embedder_config = OmegaConf.to_container(cfg.swipe_point_embedder, resolve=True)
    feature_extractor_config = OmegaConf.to_container(cfg.feature_extractor, resolve=True)

    grids = read_json(resolve_path(cfg.grids_path, original_cwd))
    grid = grids[cfg.grid_name]
    trajectory_features_statistics = read_json(resolve_path(cfg.trajectory_features_statistics_path, original_cwd))
    keyboard_tokenizer = KeyboardTokenizer(cfg.keyboard_tokenizer_labels)
    word_tokenizer = CharLevelTokenizer(resolve_path(cfg.vocab_path, original_cwd))
    word_pad_idx = word_tokenizer.char_to_idx['<pad>']

    path_to_continue_checkpoint = cfg.get("path_to_continue_checkpoint")

    resume_run_dir = get_resume_run_dir(path_to_continue_checkpoint, original_cwd)

    experiment_name = get_experiment_name(cfg, resume_run_dir)

    # Assertions
    assert 1 <= cfg.num_classes <= len(word_tokenizer.char_to_idx), \
        "num_classes should be between 1 and the number of tokens in the vocabulary"

    seed_everything(cfg.seed)

    feature_extractor = swipe_feature_extractor_factory(
        grid, keyboard_tokenizer, trajectory_features_statistics,
        feature_extractor_config)

    train_loader, val_loader = get_dataloaders(cfg, original_cwd, word_tokenizer)
    datamodule = GpuFeaturesDataModule(
        train_loader, val_loader,
        BatchFeatureBuilder(feature_extractor, word_pad_idx,
                            eos_idx=word_tokenizer.char_to_idx['<eos>']))

    log_dir = resolve_path(cfg.get("log_dir", "experiments"), original_cwd)
    if resume_run_dir is not None:
        # Passing the existing version reopens that run directory; without it
        # the logger would allocate a new one and split the run in two.
        tb_logger = pl_loggers.TensorBoardLogger(
            save_dir=str(resume_run_dir.parent.parent),
            name=resume_run_dir.parent.name,
            version=resume_run_dir.name)
    else:
        # Omitting version makes the logger allocate the next free version_N
        # under log_dir/experiment_name.
        tb_logger = pl_loggers.TensorBoardLogger(save_dir=log_dir, name=experiment_name)

    # Save configs and metadata for reproducibility
    os.makedirs(tb_logger.log_dir, exist_ok=True)
    run_dir = Path(tb_logger.log_dir)

    # Keep experiment_name in training config so prediction configs that 
    # inherit from it will also include the experiment_name.
    # (required and propagated to evaluation as metdata within predictions).
    cfg.experiment_name = experiment_name

    resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
    run_state = collect_run_state(resolved_cfg, Path(original_cwd))
    labels_path = run_dir / "keyboard_tokenizer_labels.json"

    if resume_run_dir is not None:
        # A resume is only a continuation if it runs the same code on the same
        # config. Changes that alter the architecture fail loudly when the
        # weights are loaded, but many (loss, schedule, preprocessing) would
        # load fine and silently leave one run with two incomparable halves.

        with open(run_dir / METADATA_FILENAME, encoding="utf-8") as f:
            previous_metadata = json.load(f)
        baseline = previous_metadata["fingerprint"]
        current = run_state["metadata"]["fingerprint"]
        divergent_parts = sorted(
            part for part, value in current.items() if baseline[part] != value)
        if divergent_parts and not cfg.get("allow_divergent_resume", False):
            raise RuntimeError(
                f"Cannot resume {run_dir}: {', '.join(divergent_parts)} changed since the "
                f"run started, so continuing would mix different training setups into one "
                f"run. Restore the original state (see run_metadata.json, git commit "
                f"{previous_metadata.get('git', {}).get('commit')}), or pass "
                f"allow_divergent_resume=true to continue anyway and have the difference "
                f"recorded.")
        resume_index = append_resume_record(run_dir, run_state, divergent_parts)
        if "config" in divergent_parts:
            # Kept beside the original rather than replacing it, so the run
            # directory records every config it was actually trained with.
            OmegaConf.save(cfg, run_dir / f"config.resume-{resume_index}.yaml")
            labels_path = run_dir / f"keyboard_tokenizer_labels.resume-{resume_index}.json"
    else:
        # Save as YAML (Hydra native)
        OmegaConf.save(cfg, run_dir / "config.yaml")

        # Save as JSON for compatibility with analysis scripts
        with open(run_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(resolved_cfg, f, indent=4, ensure_ascii=False)

        save_initial_run_state(run_dir, run_state)

    labels = resolved_cfg["keyboard_tokenizer_labels"]
    if labels_path.exists():
        if read_json(labels_path) != labels:
            raise ValueError(f"Keyboard tokenizer labels mismatch: {labels_path}")
    else:
        with labels_path.open("w", encoding="utf-8") as f:
            json.dump(labels, f, indent=2, ensure_ascii=False)
            f.write("\n")

    callbacks = get_callbacks(
        str(run_dir), experiment_name, cfg.early_stopping,
        run_state["metadata"])

    criterion = CrossEntropyLossWithReshape(
        ignore_index=word_pad_idx,
        label_smoothing=cfg.get("label_smoothing", 0.0))

    lr_scheduler_ctor = create_lr_scheduler_ctor(
        cfg.lr_scheduler.type,
        OmegaConf.to_container(cfg.lr_scheduler.params, resolve=True)
    )

    optimizer_ctor = create_optimizer_ctor(
        cfg.optimizer.type,
        OmegaConf.to_container(cfg.optimizer.params, resolve=True),
        no_decay_keys=cfg.optimizer.get("no_decay_keys", None)
    )

    # Validate d_model
    d_model = cfg.get("d_model")
    if d_model is None:
        raise ValueError(
            "d_model must be specified in train config. "
            "It should match the output dimension of the swipe point embedder."
        )
    validate_d_model(d_model, feature_extractor, swipe_point_embedder_config)

    model = get_model_from_configs(
        input_embedding_config=swipe_point_embedder_config,
        encoder_config=encoder_config,
        decoder_config=decoder_config,
        n_classes=cfg.num_classes,
        n_word_tokens=len(word_tokenizer.char_to_idx),
        max_out_seq_len=cfg.max_out_seq_len,
        d_model=d_model,
        device=cfg.device,
        grid=grid,
        keyboard_tokenizer=keyboard_tokenizer,
    )

    pl_model = LitNeuroswipeModel(
        model=model,
        criterion=criterion,
        word_pad_idx=word_pad_idx,
        num_classes=cfg.num_classes,
        train_batch_size=cfg.train_batch_size,
        optimizer_ctor=optimizer_ctor,
        lr_scheduler_ctor=lr_scheduler_ctor,
    )

    torch.set_float32_matmul_precision(cfg.float32_matmul_precision)

    trainer = Trainer(
        log_every_n_steps=100,
        num_sanity_val_steps=0,
        accelerator='gpu',
        precision=cfg.trainer_precision,
        callbacks=callbacks,
        logger=tb_logger,
        val_check_interval=cfg.val_check_interval
    )

    trainer.fit(pl_model, datamodule=datamodule, ckpt_path=path_to_continue_checkpoint)


if __name__ == "__main__":
    main()
