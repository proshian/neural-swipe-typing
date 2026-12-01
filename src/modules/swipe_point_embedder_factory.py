from typing import Union
import logging

import torch

from modules.swipe_point_embedders import (NearestEmbeddingWithPos,
                                           SeparateTrajAndWEightedEmbeddingWithPos,
                                           SeparateTrajAndTrainableWeightedEmbeddingWithPos,
                                           SeparateTrajAndTrainableWeightedEmbeddingWithPosV2,
                                           SeparateTrajAndNearestEmbeddingWithPos)
from ns_tokenizers import KeyboardTokenizer


logger = logging.getLogger(__name__)


def key_center(hitbox: dict) -> tuple[float, float]:
    return ((hitbox["left"] + hitbox["right"]) / 2,
            (hitbox["top"] + hitbox["bottom"]) / 2)


def get_kb_centers_tensor(grid: dict, tokenizer: KeyboardTokenizer) -> torch.Tensor:
    centers = torch.full((len(tokenizer), 2), -1.0)
    for key in grid["keys"]:
        x, y = key_center(key["hitbox"])
        centers[tokenizer.get_token(key["label"])] = torch.tensor((x, y))
    return centers


def swipe_point_embedder_factory(
    config: dict,
    device: Union[torch.device, str],
    grid: dict | None = None,
    keyboard_tokenizer: KeyboardTokenizer | None = None,
) -> torch.nn.Module:
    """
    Factory function to create a swipe point embedder based on the configuration.
    
    Parameters:
    -----------
    config: dict
        Configuration dictionary containing parameters for the embedder.
    
    Returns:
    --------
    nn.Module
        An instance of a swipe point embedder.
    """
    params = config['params']
    n_keys = len(keyboard_tokenizer) if keyboard_tokenizer is not None else params['n_keys']
    
    if config['type'] == 'nearest':
        return NearestEmbeddingWithPos(
            n_keys,
            params['key_emb_size'],
            params['max_len'],
            device,
            params['dropout']
        )
    
    elif config['type'] == 'separate_traj_and_weighted':
        return SeparateTrajAndWEightedEmbeddingWithPos(
            n_keys,
            params['key_emb_size'],
            params['max_len'],
            device,
            params['dropout']
        )
    
    elif config['type'] == 'separate_traj_and_nearest':
        return SeparateTrajAndNearestEmbeddingWithPos(
            n_keys,
            params['key_emb_size'],
            params['max_len'],
            device,
            params['dropout']
        )
    
    # TODO: leave only one of the two 'separate_traj_and_trainable_weighted' options (the one that works better)
    elif config['type'] == 'separate_traj_and_trainable_weighted' or config['type'] == 'separate_traj_and_trainable_weighted_v2':

        if grid is None or keyboard_tokenizer is None:
            raise ValueError("Trainable key weights require a layout and keyboard tokenizer")
        key_centers = get_kb_centers_tensor(grid, keyboard_tokenizer)

        logger.debug(f"Key centers tensor shape: {key_centers.shape}")
        logger.debug(f"Key centers tensor: {key_centers}")


        # TODO: leave only one of the two 'separate_traj_and_trainable_weighted' options (the one that works better)
        # Delete class_map and use the class directly
        class_map = {
            'separate_traj_and_trainable_weighted': SeparateTrajAndTrainableWeightedEmbeddingWithPos,
            'separate_traj_and_trainable_weighted_v2': SeparateTrajAndTrainableWeightedEmbeddingWithPosV2
        }
        
        return class_map[config['type']](
            n_keys,
            params['key_emb_size'],
            params['max_len'],
            device,
            params['dropout'],
            key_centers=key_centers
        )
    
    else:
        raise ValueError(f"Unknown swipe point embedder type: {config['type']}")
