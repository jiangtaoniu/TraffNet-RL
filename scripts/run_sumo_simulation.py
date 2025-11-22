"""
run_sumo_simulation.py

Main entry point for running a SUMO simulation with a trained Actor-Critic agent.

This script orchestrates the interaction between the live SUMO simulation and the
trained models. It performs the following steps in a loop:
1.  Retrieves raw data from the running SUMO simulation (via TraCI).
2.  Processes the raw data into a DGL graph, compatible with the world model.
3.  Uses the pre-trained world model to extract a latent state representation.
4.  Feeds the latent state to the trained Actor model to select an action
    (i.e., a traffic light phase) for each controlled intersection.
5.  Applies the selected actions back into the SUMO simulation.
6.  Advances the simulation by one step.

Usage:
    # Ensure SUMO_HOME environment variable is set.
    python scripts/run_sumo_simulation.py --config configs/simulation.yaml
"""

import argparse
import os
import sys
import yaml
from pathlib import Path
import torch

# Add project root to system path
sys.path.append(str(Path(__file__).resolve().parents[1]))

# Import models and utilities
from traffnet.models.actor_critic import ActorCritic
from traffnet.models.traffic_prediction_model import PredTraffModel_sumosy

# Attempt to import TraCI, the SUMO API client
try:
    import traci
except ImportError:
    # If traci is not in the standard path, try to find it in SUMO_HOME
    if 'SUMO_HOME' in os.environ:
        sys.path.append(os.path.join(os.environ['SUMO_HOME'], 'tools'))
        import traci
    else:
        raise ImportError("Could not import traci. Please set the SUMO_HOME environment variable.")

def get_live_graph_from_sumo(world_model: torch.nn.Module) -> 'dgl.DGLGraph':
    """
    **Placeholder Function**
    
    This is a critical and currently unimplemented function. Its responsibility
    is to query the live SUMO simulation via TraCI for all necessary data
    (e.g., vehicle counts, speeds, detector data) and construct a DGL graph
    in real-time that has the exact same structure and feature format as the
    graphs the world model was trained on.

    Args:
        world_model (torch.nn.Module): The world model, which may contain graph structure info.

    Returns:
        dgl.DGLGraph: A DGL graph representing the current state of the simulation.
    """
    print("Warning: `get_live_graph_from_sumo` is a placeholder and not implemented.")
    print("This function needs to be developed to connect live SUMO data to the model.")
    
    # In a real implementation, this would involve:
    # 1. Getting a list of all edges/lanes, junctions, etc.
    # 2. Querying TraCI for data like `traci.edge.getLastStepVehicleNumber(edge_id)`.
    # 3. Building the heterogeneous graph structure (nodes, edges).
    # 4. Populating the graph's node and edge features with the queried data.
    
    # For now, return a dummy graph with the correct structure but dummy features.
    # This requires knowing the number of nodes of each type.
    num_nodes_dict = {
        'od': world_model.num_od,
        'path': world_model.num_paths,
        'segment': world_model.num_segments,
        'light': world_model.num_lights
    }
    # This is a simplified graph and will likely fail without the correct edges.
    dummy_graph = dgl.heterograph({('segment', 'connects_to', 'segment'): ([0], [0])}, num_nodes_dict=num_nodes_dict)
    
    # We would also need to add all the features the model expects.
    # e.g., dummy_graph.nodes['segment'].data['minmax_feat'] = torch.zeros(...)
    
    return dummy_graph


def run_simulation(config: dict):
    """
    Main simulation loop.
    """
    sim_cfg = config['simulation']
    device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))

    # --- 1. Load Models ---
    # Load Actor-Critic agent
    agent_cfg = config['agent']
    actor_checkpoint_path = Path(agent_cfg['checkpoint_path'])
    # This input_dim is a placeholder. It should be determined from the world model.
    agent = ActorCritic(config=agent_cfg, num_actions=agent_cfg['num_actions'], z_dim=128, h_dim=0)
    agent.load_state_dict(torch.load(actor_checkpoint_path, map_location=device))
    agent.to(device)
    agent.eval()
    print(f"Actor-Critic agent loaded from {actor_checkpoint_path}")

    # Load World Model (needed to get state representation)
    world_model_cfg = config['world_model']
    world_model_path = Path(world_model_cfg['checkpoint_path'])
    # Instantiating the model requires its own config. This is a known complexity.
    # We use a dummy config here as a placeholder.
    world_model = PredTraffModel_sumosy(**world_model_cfg['dummy_config'], device=device)
    world_model.load_state_dict(torch.load(world_model_path, map_location=device))
    world_model.to(device)
    world_model.eval()
    print(f"World model loaded from {world_model_path}")


    # --- 2. Start SUMO Simulation ---
    sumo_cmd = [
        'sumo-gui' if sim_cfg['use_gui'] else 'sumo',
        '-c', sim_cfg['config_file']
    ]
    traci.start(sumo_cmd)
    print("SUMO simulation started.")

    # --- 3. Simulation Loop ---
    step = 0
    controlled_junctions = traci.trafficlight.getIDList()
    print(f"Controlling junctions: {controlled_junctions}")

    while step < sim_cfg['simulation_steps']:
        traci.simulationStep()
        
        # a. Get live graph state from SUMO
        live_graph = get_live_graph_from_sumo(world_model).to(device)

        # b. Get latent state from world model
        with torch.no_grad():
            _, _, z, h = world_model(live_graph)

        # c. Agent selects actions
        with torch.no_grad():
            actions = agent.policy(z, h, temperature=0).squeeze().cpu().numpy()

        # d. Apply actions to controlled junctions
        for i, junction_id in enumerate(controlled_junctions):
            # The mapping from action (e.g., integer 0-6) to a specific
            # traffic light phase string (e.g., "GrGr") needs to be defined.
            # This is a placeholder.
            action_phase = str(actions[i]) 
            traci.trafficlight.setPhase(junction_id, action_phase)

        step += 1
        if step % 100 == 0:
            print(f"Simulation step: {step}")

    # --- 4. End Simulation ---
    traci.close()
    print("SUMO simulation finished.")


def main(config_path: str):
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        run_simulation(config)
    except FileNotFoundError:
        print(f"Error: Config file not found at {config_path}")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run SUMO simulation with a trained RL agent.")
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help="Path to the YAML configuration file for the simulation."
    )
    args = parser.parse_args()
    main(args.config)
