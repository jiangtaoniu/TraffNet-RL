"""
train_model.py

Main entry point for training the TraffNet prediction model.

Reads the main training configuration from a YAML file, initializes the
Trainer, and executes the training and validation process.

Usage:
    python scripts/train_model.py --config configs/training_main.yaml
"""
import argparse
import yaml
import torch
from pathlib import Path

# To allow imports from the 'src' directory
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))

from traffnet.training.trainer import Trainer

def main(config_path: str):
    """
    Initializes and runs the main training process.

    Args:
        config_path (str): Path to the YAML configuration file.
    """
    # --- Load Configuration ---
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print("Main training configuration loaded successfully.")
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
    trainer = Trainer(config, device)
    trainer.run()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Script for training the TraffNet prediction model.")
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help="Path to the YAML configuration file for main training."
    )
    args = parser.parse_args()

    main(args.config)
