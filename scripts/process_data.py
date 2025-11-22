"""
process_data.py

This script serves as the main entry point for the entire data processing pipeline.
It reads a YAML configuration file to get all necessary parameters and then
sequentially executes the four main stages of data processing defined in
`traffnet.data.graph_processing`:

1.  Build Base Topology
2.  Generate Graph Sequence
3.  Embed Features
4.  Generate Training Samples (Windowing and Labeling)

Usage:
    python scripts/process_data.py --config configs/data_processing.yaml
"""
import os
import argparse
import yaml
from pathlib import Path

# To allow imports from the 'src' directory
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))

from traffnet.data.graph_processing import (
    build_base_hetero_graph,
    generate_graph_sequence,
    embed_features_in_sequence,
    generate_training_samples,
)

def main(config_path: str):
    """
    Executes the full data processing pipeline based on a configuration file.

    Args:
        config_path (str): Path to the YAML configuration file.
    """
    # --- Load Configuration ---
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print("Configuration loaded successfully:")
        print(config)
    except FileNotFoundError:
        print(f"Error: Configuration file not found at {config_path}")
        return
    except Exception as e:
        print(f"Error loading YAML configuration: {e}")
        return

    # --- Setup Paths ---
    # Use pathlib for robust path management
    base_dir = Path(config['paths']['base_dir'])
    
    # Find the latest raw data folder
    raw_data_root = base_dir / config['paths']['raw_data_root']
    subfolders = sorted([f for f in raw_data_root.iterdir() if f.is_dir()])
    if not subfolders:
        raise NotADirectoryError(f"No data subfolders found in '{raw_data_root}'.")
    raw_data_dir = subfolders[-1]
    print(f"\nUsing latest raw data directory: {raw_data_dir}")

    # Define paths for intermediate and final data products
    processed_data_dir = base_dir / config['paths']['processed_data_dir']
    base_graph_path = processed_data_dir / '1_base_topology' / 'base_graph.bin'
    featureless_graphs_dir = processed_data_dir / '2_featureless_graphs'
    featured_graphs_dir = processed_data_dir / '3_featured_graphs'
    final_samples_dir = processed_data_dir / '4_final_samples'

    # --- Execute Pipeline Stages ---
    pipeline_config = config['pipeline']
    
    if 'build_base_topology' in pipeline_config['run_stages']:
        build_base_hetero_graph(
            raw_data_dir=str(raw_data_dir),
            output_path=str(base_graph_path)
        )

    if 'generate_graph_sequence' in pipeline_config['run_stages']:
        generate_graph_sequence(
            base_graph_path=str(base_graph_path),
            output_dir=str(featureless_graphs_dir),
            num_timesteps=pipeline_config['num_timesteps']
        )

    if 'embed_features' in pipeline_config['run_stages']:
        embed_features_in_sequence(
            raw_data_dir=str(raw_data_dir),
            base_graph_path=str(base_graph_path),
            featureless_graphs_dir=str(featureless_graphs_dir),
            output_dir=str(featured_graphs_dir),
            num_timesteps=pipeline_config['num_timesteps']
        )

    if 'generate_samples' in pipeline_config['run_stages']:
        generate_training_samples(
            raw_data_dir=str(raw_data_dir),
            base_graph_path=str(base_graph_path),
            featured_graphs_dir=str(featured_graphs_dir),
            output_dir=str(final_samples_dir),
            splits=pipeline_config['splits'],
            window_width=pipeline_config['window_width']
        )
    
    print("\nData processing pipeline finished.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Main script for the traffic data processing pipeline.")
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help="Path to the YAML configuration file for data processing."
    )
    args = parser.parse_args()
    
    main(args.config)
