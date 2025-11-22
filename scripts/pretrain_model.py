"""
pretrain_model.py

Entry point for the model pre-training phase.

Reads the pre-training configuration from a YAML file, initializes the
Pretrainer, and executes the training process.

Usage:
    python scripts/pretrain_model.py --config configs/pretraining.yaml
"""
import argparse
import yaml
import torch
from pathlib import Path

# To allow imports from the 'src' directory
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))

from traffnet.training.pretrainer import Pretrainer

def main(config_path: str):
    """
    Initializes and runs the pre-training process.

    Args:
        config_path (str): Path to the YAML configuration file.
    """
    # --- Load Configuration ---
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print("Pre-training configuration loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Configuration file not found at {config_path}")
        return
    except Exception as e:
        print(f"Error loading YAML configuration: {e}")
        return

    # --- Setup Device ---
    device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")

    # --- Initialize and Run Pretrainer ---
    pretrainer = Pretrainer(config, device)
    pretrainer.run()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Script for pre-training the route learning model.")
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help="Path to the YAML configuration file for pre-training."
    )
    args = parser.parse_args()

    main(args.config)
