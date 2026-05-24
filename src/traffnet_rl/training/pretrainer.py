"""
pretrainer.py

Contains the training engine for the pre-training phase of the
Route Learning Model. The goal is to initialize the model weights
by training on a simpler, proxy task before the main downstream task.
"""
import time
from datetime import datetime
import torch
from torch.utils.data import DataLoader
from dgl import load_graphs
from tqdm import tqdm
from pathlib import Path
from typing import Tuple

# Need to resolve imports from the new structure
from traffnet_rl.data.pretrain_dataset import PreTrainRouteLearningDataset, collect_fn_preSelPath
from traffnet_rl.models.pretrainable_route_choice_model import PretrainRouteLearningModel
from traffnet_rl.utils.general_utils import getPathMaxSize

class Pretrainer:
    """
    A class to manage the pre-training process.
    """
    def __init__(self, config: dict, device: torch.device):
        """
        Initializes the Pretrainer.

        Args:
            config (dict): A dictionary containing pre-training configuration.
            device (torch.device): The device (CPU/CUDA) to run training on.
        """
        self.config = config
        self.device = device
        self.output_dir = Path(config['paths']['output_dir']) / f"pretrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _prepare_dataloaders(self) -> Tuple[DataLoader, DataLoader]:
        """Initializes and returns the training and validation dataloaders."""
        train_cfg = self.config['data']['train']
        val_cfg = self.config['data']['val']
        
        # Use a base path for processed data
        processed_data_path = Path(self.config['paths']['processed_data_dir'])
        featured_graphs_path_template = str(processed_data_path / '3_featured_graphs' / 'featured_graph_{}.bin')

        train_dataset = PreTrainRouteLearningDataset(
            timestamps=train_cfg['num_samples'],
            window_width=self.config['model']['window_width'],
            start_idx=train_cfg['start_idx'],
            HeteroGraph_WithFeatures_filePath=featured_graphs_path_template
        )
        train_dataloader = DataLoader(
            dataset=train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            collate_fn=collect_fn_preSelPath
        )
        print(f"Training dataloader ready: {len(train_dataloader)} batches.")

        val_dataset = PreTrainRouteLearningDataset(
            timestamps=val_cfg['num_samples'],
            window_width=self.config['model']['window_width'],
            start_idx=val_cfg['start_idx'],
            HeteroGraph_WithFeatures_filePath=featured_graphs_path_template
        )
        val_dataloader = DataLoader(
            dataset=val_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=False,
            collate_fn=collect_fn_preSelPath
        )
        print(f"Validation dataloader ready: {len(val_dataloader)} batches.")
        
        return train_dataloader, val_dataloader

    def run(self):
        """Executes the entire pre-training and validation loop."""
        # --- 1. Setup Model ---
        model_cfg = self.config['model']
        processed_data_path = Path(self.config['paths']['processed_data_dir'])
        base_graph = load_graphs(str(processed_data_path / '1_base_topology' / 'base_graph.bin'))[0][0]
        
        # This part for getting max path size needs a raw data path.
        # It's better to compute this during data processing and save it.
        # For now, we point to the original location.
        raw_data_root = Path(self.config['paths']['raw_data_root'])
        latest_raw_folder = sorted([f for f in raw_data_root.iterdir() if f.is_dir()])[-1]
        path_mapping_file = latest_raw_folder / "5_traffic_odPath_mapping.csv"
        
        _, path_max_len_segment_light = getPathMaxSize(str(path_mapping_file))

        model = PretrainRouteLearningModel(
            pathMaxLength=path_max_len_segment_light,
            num_segments=base_graph.num_nodes('segment') + base_graph.num_nodes('light'),
            **model_cfg['architecture']
        ).to(self.device)
        print(model)

        criterion = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config['training']['learning_rate'])
        
        # --- 2. Setup Data ---
        train_loader, val_loader = self._prepare_dataloaders()

        # --- 3. Training Loop ---
        min_val_loss = float('inf')
        epochs = self.config['training']['epochs']

        print(f"\n--- Starting Pre-training for {epochs} Epochs ---")
        for epoch in range(epochs):
            epoch_start_time = time.time()

            # Train one epoch
            model.train()
            train_loss = 0
            train_tqdm = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
            for batch_graph_seq, labels in train_tqdm:
                batch_graph_seq = batch_graph_seq.to(self.device)
                labels = labels.reshape(-1, 1).to(torch.float32).to(self.device)

                optimizer.zero_grad()
                logits, _ = model(batch_graph_seq)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                train_tqdm.set_postfix({'loss': loss.item()})
            avg_train_loss = train_loss / len(train_loader)

            # Validate one epoch
            model.eval()
            val_loss = 0
            val_tqdm = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
            with torch.no_grad():
                for batch_graph_seq, labels in val_tqdm:
                    batch_graph_seq = batch_graph_seq.to(self.device)
                    labels = labels.reshape(-1, 1).to(torch.float32).to(self.device)
                    logits, _ = model(batch_graph_seq)
                    loss = criterion(logits, labels)
                    val_loss += loss.item()
                    val_tqdm.set_postfix({'loss': loss.item()})
            avg_val_loss = val_loss / len(val_loader)
            
            epoch_time = time.time() - epoch_start_time

            # --- 4. Logging and Saving ---
            log_msg = (f"[Epoch: {epoch+1:02d}] Train Loss: {avg_train_loss:.6f} | "
                       f"Val Loss: {avg_val_loss:.6f} | Time: {epoch_time:.2f}s")
            print(log_msg)
            with open(self.output_dir / 'log.txt', 'a') as f:
                f.write(log_msg + '\n')

            if avg_val_loss < min_val_loss:
                print(f"Validation loss improved ({min_val_loss:.6f} -> {avg_val_loss:.6f}). Saving model...")
                min_val_loss = avg_val_loss
                torch.save(model.state_dict(), self.output_dir / 'best_model.pth')
                
        print(f"Pre-training finished. Best model saved to {self.output_dir}")
