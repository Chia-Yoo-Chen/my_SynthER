# Utilities for diffusion.
from typing import Optional, List, Union, Dict

import minari
import gin
import gymnasium as gym
import numpy as np
import torch
from torch import nn

from gymnasium import spaces

# GIN-required Imports.
from synther.diffusion.denoiser_network import ResidualMLPDenoiser
#from elucidated_diffusion import ElucidatedDiffusion
from synther.diffusion.norm import normalizer_factory


# Make transition dataset from data.
@gin.configurable
def make_minari_inputs(dataset_id: str, modelled_terminals: bool = False, download: bool = True) -> np.ndarray:
    """Create inputs from Minari dataset"""
    print(f"Loading Minari dataset: {dataset_id}")
    
    dataset = minari.load_dataset(dataset_id, download=download)
    print(f"Successfully loaded {dataset_id}")
    
    # Extract data from episodes
    all_observations = []
    all_actions = []
    all_rewards = []
    all_next_observations = []
    all_terminals = []
    
    for episode in dataset:
        if isinstance(episode.observations, dict):
            obs_all = episode.observations['observation']
        else:
            obs_all = episode.observations
        
        obs = obs_all[:-1]  # All but last observation
        next_obs = obs_all[1:]  # All but first observation
        actions = episode.actions
        rewards = episode.rewards
        terminals = episode.terminations
        
        all_observations.append(obs)
        all_actions.append(actions)
        all_rewards.append(rewards)
        all_next_observations.append(next_obs)
        all_terminals.append(terminals)
    
    # Concatenate all episodes
    observations = np.concatenate(all_observations, axis=0)
    actions = np.concatenate(all_actions, axis=0)
    rewards = np.concatenate(all_rewards, axis=0)
    next_observations = np.concatenate(all_next_observations, axis=0)
    terminals = np.concatenate(all_terminals, axis=0)
    
    print(f"Loaded {len(observations)} transitions from Minari dataset")
    
    # Create inputs in the same format as original
    inputs = np.concatenate([observations, actions, rewards[:, None], next_observations], axis=1)
    if modelled_terminals:
        inputs = np.concatenate([inputs, terminals[:, None]], axis=1)

    return inputs.astype(np.float32)  # shape: (n_transitions, n_features)


# Convert diffusion samples back to (s, a, r, s') format.
@gin.configurable
def split_diffusion_samples(
        samples: Union[np.ndarray, torch.Tensor],
        env: gym.Env,
        modelled_terminals: bool = False,
        terminal_threshold: Optional[float] = None,
):
    # Compute dimensions from env

    if isinstance(env.observation_space, spaces.Dict):
        obs_dim = env.observation_space['observation'].shape[0]
    else:
        obs_dim = env.observation_space.shape[0]


    action_dim = env.action_space.shape[0]
    # Split samples into (s, a, r, s') format
    obs = samples[:, :obs_dim]
    actions = samples[:, obs_dim:obs_dim + action_dim]
    rewards = samples[:, obs_dim + action_dim]
    next_obs = samples[:, obs_dim + action_dim + 1: obs_dim + action_dim + 1 + obs_dim]
    if modelled_terminals:
        terminals = samples[:, -1]
        if terminal_threshold is not None:
            if isinstance(terminals, torch.Tensor):
                terminals = (terminals > terminal_threshold).float()
            else:
                terminals = (terminals > terminal_threshold).astype(np.float32)
        return obs, actions, rewards, next_obs, terminals
    else:
        return obs, actions, rewards, next_obs


@gin.configurable
def construct_diffusion_model(
        inputs: torch.Tensor,
        normalizer_type: str,
        denoising_network: nn.Module,
        disable_terminal_norm: bool = False,
        skip_dims: List[int] = [],
        cond_dim: Optional[int] = None,
):
    from .elucidated_diffusion import ElucidatedDiffusion

    event_dim = inputs.shape[1]
    model = denoising_network(d_in=event_dim, cond_dim=cond_dim)

    if disable_terminal_norm:
        terminal_dim = event_dim - 1
        if terminal_dim not in skip_dims:
            skip_dims.append(terminal_dim)

    if skip_dims:
        print(f"Skipping normalization for dimensions {skip_dims}.")

    normalizer = normalizer_factory(normalizer_type, inputs, skip_dims=skip_dims)

    return ElucidatedDiffusion(
        net=model,
        normalizer=normalizer,
        event_shape=[event_dim],
    )
