"""
train_actor.py

Main entry point for training the Actor-Critic agent.

This script reads the actor training configuration from a YAML file,
initializes the ActorTrainer (which in turn loads a pre-trained world model),
and executes the model-based reinforcement learning process.

Usage:
    python scripts/train_actor.py --config configs/actor_training.yaml
"""
import argparse
import yaml
import torch
from pathlib import Path

# To allow imports from the 'src' directory
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))

from traffnet.training.actor_trainer import ActorTrainer

def main(config_path: str):
    """
    Initializes and runs the actor training process.

    Args:
        config_path (str): Path to the YAML configuration file.
    """
    # --- Load Configuration ---
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print("Actor training configuration loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Configuration file not found at {config_path}")
        return
    except Exception as e:
        print(f"Error loading YAML configuration: {e}")
        return

    # --- Setup Device ---
    device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")

    # --- Initialize and Run Trainer ---
    try:
        trainer = ActorTrainer(config, device)
        trainer.run()
    except FileNotFoundError as e:
        print(f"\nError initializing trainer: {e}")
        print("Please ensure the main prediction model has been trained and a checkpoint exists.")
    except Exception as e:
        print(f"\nAn unexpected error occurred during actor training: {e}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Script for training the Actor-Critic agent.")
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help="Path to the YAML configuration file for actor training."
    )
    args = parser.parse_args()

    main(args.config)
