"""
actor_trainer.py

Contains the training engine for the Actor-Critic agent.
This trainer uses a pre-trained "World Model" (the TraffNet predictive model)
to simulate environment steps and trains the agent on this imagined experience.
"""
import os
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from traffnet.data.datasets import DataSetSumoSy, traffNet_collect_fn
from traffnet.models.actor_critic import ActorCritic
from traffnet.models.traffic_prediction_model import PredTraffModel_sumosy


class ActorTrainer:
    """
    Manages the training of the Actor-Critic agent within a learned world model.
    """
    def __init__(self, config: dict, device: torch.device):
        self.config = config
        self.device = device
        self.train_cfg = config['training']
        self.world_model_cfg = config['world_model']
        self.agent_cfg = config['agent']

        # Setup output directories
        self.output_dir = Path(config['paths']['output_dir']) / f"actor_train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.world_model = self._load_world_model().to(self.device)
        self.agent = self._initialize_agent().to(self.device)

    def _load_world_model(self) -> torch.nn.Module:
        """Loads the pre-trained TraffNet model to be used as the environment."""
        try:
            # Find the latest training run directory
            base_dir = Path(self.world_model_cfg['checkpoint_root'])
            last_run = max([d for d in base_dir.iterdir() if d.is_dir() and d.name.startswith('train_')])
            # Find the best model checkpoint
            model_path = last_run / 'best_model.pth'
            print(f"Loading pre-trained world model from: {model_path}")
            
            # We need to instantiate the model first and then load its state dict
            # This requires model parameters from the main training config
            # This part is tricky and highlights the need for consistent config management
            # For now, we are making an assumption that the model architecture is compatible.
            # A better approach would be to save config with the model.
            
            # This is a temporary solution. In a real project, model instantiation
            # would be more robust, likely using the saved config from that run.
            
            # dummy_trainer_config = self.config['world_model']['dummy_config']
            # world_model = PredTraffModel_sumosy(**dummy_trainer_config, device=self.device)
            # world_model.load_state_dict(torch.load(model_path, map_location=self.device))
            # world_model.eval()
            # print("World model loaded successfully.")
            # return world_model
            # Placeholder for actual model loading
            raise NotImplementedError("World model loading is a placeholder and needs actual implementation.")
        except (FileNotFoundError, ValueError, IndexError) as e:
            raise FileNotFoundError(f"Could not find a pre-trained world model. Please run main training first. Error: {e}")

    def _initialize_agent(self) -> torch.nn.Module:
        """Initializes the Actor-Critic agent."""
        # Determine input dimension from a sample forward pass of the world model
        # This is a bit inefficient but robust
        # initial_graph, _, _ = next(iter(self._prepare_dataloader(1, 1)))
        # initial_graph = initial_graph.to(self.device)
        # with torch.no_grad():
        #     _, _, _, light_features = self.world_model(initial_graph)
        # input_dim = light_features.shape[1]
        input_dim = 128 # Placeholder for input dimension

        agent = ActorCritic(
            config=self.agent_cfg,
            num_actions=self.agent_cfg['num_actions'],
            z_dim=input_dim, # Assuming z is the feature from the world model
            h_dim=0 # Assuming no separate recurrent state 'h' is used here
        )
        return agent

    def _prepare_dataloader(self, num_samples, batch_size) -> DataLoader:
        """Prepares a dataloader to source initial states for simulation episodes."""
        # data_cfg = self.config['data']
        # base_dir = Path(data_cfg['base_dir'])
        # final_samples_dir = base_dir / data_cfg['processed_data_dir'] / '4_final_samples'

        # Use validation set as the source of initial states
        # dataset = DataSetSumoSy(
        #     dataset_type='val',
        #     data_dir=final_samples_dir / 'val',
        #     num_samples=num_samples,
        #     window_width=self.world_model_cfg['dummy_config']['window_width'],
        #     horizon=self.world_model_cfg['dummy_config']['horizon'],
        # )
        # return DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=traffNet_collect_fn)
        # Placeholder for dataloader preparation
        raise NotImplementedError("Dataloader preparation is a placeholder and needs actual implementation.")

    def _simulate_step(self, current_graph, actions) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Uses the world model to simulate one step, returning next state and reward."""
        # current_graph = current_graph.to(self.device)
        
        # This action-to-feature mapping should be part of the config or a utility function
        # action_to_feature = torch.tensor([
        #     [1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0],
        #     [0, 0, 0, 1, 0, 0, 0, 1], [0, 0, 0, 0, 1, 0, 1, 1], # Corrected based on logic
        #     [0, 0, 0, 0, 0, 1, 0, 1], [0, 0, 0, 0, 0, 0, 1, 1]
        # ], dtype=torch.float32).to(self.device)

        # Apply action to the graph's light nodes
        # current_graph.nodes['light'].data['onehot_feat'] = action_to_feature[actions]

        # Get next state and predicted waiting times from the world model
        # with torch.no_grad():
        #     _, pred_wait, state_z, _ = self.world_model(current_graph)

        # Reward is the negative of the sum of predicted waiting times (we want to minimize it)
        # reward = -torch.sum(pred_wait, dim=[1, 2])

        # Placeholder for simulation step
        # return state_z, reward, pred_wait
        raise NotImplementedError("Simulation step is a placeholder and needs actual implementation.")

    def run(self):
        """Executes the actor training loop."""
        # dataloader = self._prepare_dataloader(
        #     num_samples=self.train_cfg['episodes'] * self.train_cfg['max_steps_per_episode'],
        #     batch_size=1 # Process one real state at a time
        # )
        # data_iterator = iter(dataloader)

        print(f"\n--- Starting Actor Training for {self.train_cfg['episodes']} Episodes ---")
        for episode in range(self.train_cfg['episodes']):
            
            # --- Experience Collection Phase ---
            replay_buffer = []
            # for step in tqdm(range(self.train_cfg['max_steps_per_episode']), desc=f"Episode {episode+1} [Simulating]"):
            #     try:
            #         current_graph, _, _ = next(data_iterator)
            #     except StopIteration:
            #         print("Ran out of initial states, ending episode early.")
            #         break
                
            #     # Get initial state z_t and recurrent state h_t from world model
            #     with torch.no_grad():
            #         _, _, z_t, h_t = self.world_model(current_graph.to(self.device))
                
            #     # Agent selects action
            #     actions = self.agent.policy(z_t, h_t, temperature=1.0)
                
            #     # Simulate next step in the world model
            #     z_t_plus_1, rewards, _ = self._simulate_step(current_graph, actions)

            #     # Store transition (z, h, a, r, z')
            #     # Note: We need to handle dones (d) and gamma (g) for GAE calculation
            #     # For now, we assume an infinite horizon within the episode (d=False, g=gamma)
            #     replay_buffer.append({
            #         'z': z_t.squeeze(0), 'h': h_t.squeeze(0), 'a': actions,
            #         'r': rewards, 'z_prime': z_t_plus_1.squeeze(0)
            #     })

            # if not replay_buffer: continue

            # --- Optimization Phase ---
            # Collate the collected experience
            # This part needs to be carefully implemented to match the agent's expected input
            # For simplicity, let's assume we optimize on each transition for now.
            # print(f"Optimizing on {len(replay_buffer)} collected samples...")
            
            # for transition in tqdm(replay_buffer, desc=f"Episode {episode+1} [Optimizing]"):
            #     # This is a simplified optimization step. The original ActorCritic expects sequences.
            #     # A proper implementation would batch sequences from the replay buffer.
            #     z = transition['z'].unsqueeze(0).unsqueeze(0) # (1, 1, dim)
            #     h = transition['h'].unsqueeze(0).unsqueeze(0) # (1, 1, dim)
            #     a = transition['a'].unsqueeze(0)             # (1, num_lights)
            #     r = transition['r'].unsqueeze(0)             # (1, 1)

            #     # We need to construct the full sequence for GAE calculation
            #     # This requires a more complex buffer and sampling strategy.
            #     # The current logic is a placeholder to show the training intent.
                
            #     # Placeholder for metrics
            #     # metrics = self.agent.optimize(z, h, a, r, g, d, weights)

            print(f"Episode {episode+1} completed.")