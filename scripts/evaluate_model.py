"""
evaluate_model.py

Entry point for evaluating a trained TraffNet prediction model.

Reads an evaluation configuration from a YAML file, loads the specified
model checkpoint and dataset, and then runs the evaluation function to
compute and print performance metrics (e.g., MAE, RMSE).

Usage:
    python scripts/evaluate_model.py --config configs/evaluation.yaml
"""
import argparse
import yaml
import torch
from pathlib import Path

# To allow imports from the 'src' directory
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))

from traffnet.data.datasets import DataSetSumoSy, traffNet_collect_fn
from traffnet.utils.eval_utils import evaluateTraff_sumosy
from traffnet.models.traffic_prediction_model import PredTraffModel_sumosy # Needed to load the model
from torch.utils.data import DataLoader

def main(config_path: str):
    """
    Initializes and runs the model evaluation process.

    Args:
        config_path (str): Path to the YAML configuration file.
    """
    # --- Load Configuration ---
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print("Evaluation configuration loaded successfully.")
    except FileNotFoundError:
        print(f"Error: Configuration file not found at {config_path}")
        return
    except Exception as e:
        print(f"Error loading YAML configuration: {e}")
        return

    eval_cfg = config['evaluation']
    
    # --- Setup Device ---
    device = torch.device(eval_cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")

    # --- Load Dataset ---
    data_cfg = config['data']
    base_dir = Path(data_cfg['base_dir'])
    final_samples_dir = base_dir / data_cfg['processed_data_dir'] / '4_final_samples'
    
    test_dataset = DataSetSumoSy(
        dataset_type='test', # Use the test split
        data_dir=final_samples_dir / 'test',
        num_samples=data_cfg['test']['num_samples'],
        window_width=config['model']['window_width'],
        horizon=config['model']['horizon'],
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=eval_cfg['batch_size'], 
        shuffle=False, 
        collate_fn=traffNet_collect_fn
    )
    print(f"Test dataloader ready with {len(test_loader)} batches.")

    # --- Load Model ---
    try:
        model_path = Path(eval_cfg['model_checkpoint_path'])
        # The original code saved the whole model, not just the state_dict.
        # This is less portable but we will follow it for now.
        model = torch.load(model_path, map_location=device)
        model.to(device)
        model.eval()
        print(f"Model loaded successfully from {model_path}")
    except FileNotFoundError:
        print(f"Error: Model checkpoint not found at {model_path}")
        return
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # --- Run Evaluation ---
    print("\nStarting evaluation...")
    evaluateTraff_sumosy(
        dataloader=test_loader,
        model=model,
        # edgeNum and modelName are placeholders from the old script.
        # These should ideally be derived from data or config.
        edgeNum=eval_cfg['num_segments'], 
        modelName="TraffNet",
        out_len=config['model']['horizon']
    )
    print("\nEvaluation finished.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Script for evaluating the TraffNet prediction model.")
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help="Path to the YAML configuration file for evaluation."
    )
    args = parser.parse_args()
    main(args.config)
