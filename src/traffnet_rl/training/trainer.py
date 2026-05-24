"""
trainer.py

Contains the main training engine for the TraffNet-RL model.
This trainer handles the multi-task learning problem of predicting both
segment flow and waiting times, incorporating a dynamic loss balancing
mechanism to ensure stable training.
"""

import time
from datetime import datetime
import torch
from torch.utils.data import DataLoader
from dgl import load_graphs
from tqdm import tqdm
from pathlib import Path
from typing import Tuple

# To be resolved after moving all files
from traffnet_rl.data.dataset import DataSetSumoSy, traffnet_rl_collect_fn
from traffnet_rl.models.traffic_prediction_model import PredTraffModel_sumosy
from traffnet_rl.utils.general_utils import getPathMaxSize

class Trainer:
    """
    Manages the main training and validation loop for the TraffNet-RL model.
    """
    def __init__(self, config: dict, device: torch.device):
        self.config = config
        self.device = device
        self.train_cfg = config['training']
        
        # Setup output directories
        self.output_dir = Path(config['paths']['output_dir']) / f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.pred_labels_dir = self.output_dir / 'predictions'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pred_labels_dir.mkdir(exist_ok=True)

        # Initialize dynamic loss balancer
        self.loss_balancer = self.DynamicLossBalancer(
            initial_flow_loss=self.train_cfg['loss_balancer']['initial_flow_loss'],
            initial_wait_loss=self.train_cfg['loss_balancer']['initial_wait_loss'],
            alpha=self.train_cfg['loss_balancer']['ema_alpha']
        )
        
        self.start_epoch = 0
        self.model = self._initialize_model()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.train_cfg['learning_rate'])
        self.criterion = torch.nn.MSELoss()

    class DynamicLossBalancer:
        """A helper class to manage dynamic loss scaling using EMA."""
        def __init__(self, initial_flow_loss, initial_wait_loss, alpha):
            self.initial_flow_loss = initial_flow_loss
            self.initial_wait_loss = initial_wait_loss
            self.avg_flow_loss = initial_flow_loss
            self.avg_wait_loss = initial_wait_loss
            self.alpha = alpha
            self.w1, self.w2 = 1.0, 1.0 # Task importance weights

        def scale_losses(self, flow_loss, wait_loss):
            scaled_flow = flow_loss / self.avg_flow_loss
            scaled_wait = wait_loss / self.avg_wait_loss
            return self.w1 * scaled_flow + self.w2 * scaled_wait

        def update_averages(self, epoch, current_avg_flow, current_avg_wait):
            if epoch == 0 and self.avg_flow_loss == self.initial_flow_loss:
                self.avg_flow_loss = current_avg_flow
                self.avg_wait_loss = current_avg_wait
            else:
                self.avg_flow_loss = self.alpha * self.avg_flow_loss + (1 - self.alpha) * current_avg_flow
                self.avg_wait_loss = self.alpha * self.avg_wait_loss + (1 - self.alpha) * current_avg_wait

    def _initialize_model(self) -> torch.nn.Module:
        """Initializes the prediction model and loads from checkpoint if available."""
        paths_cfg = self.config['paths']
        model_cfg = self.config['model']
        
        base_dir = Path(paths_cfg['base_dir'])
        processed_data_dir = base_dir / paths_cfg['processed_data_dir']
        raw_data_root = base_dir / paths_cfg['raw_data_root']
        latest_raw_folder = sorted([f for f in raw_data_root.iterdir() if f.is_dir()])[-1]

        base_graph = load_graphs(str(processed_data_dir / '1_base_topology' / 'base_graph.bin'))[0][0]
        
        path_max_len_segment, path_max_len_segment_light = getPathMaxSize(
            str(latest_raw_folder / "5_traffic_odPath_mapping.csv")
        )

        model = PredTraffModel_sumosy(
            pathMaxLength_SegmentLight=path_max_len_segment_light,
            pathMaxLength_Segment=path_max_len_segment,
            num_segmentLight=base_graph.num_nodes('segment') + base_graph.num_nodes('light'),
            num_segments=base_graph.num_nodes('segment'),
            window_width=model_cfg['window_width'],
            horizon=model_cfg['horizon'],
            device=self.device,
            **model_cfg['architecture']
        ).to(self.device)
        
        print(model)

        # Resume from checkpoint if enabled
        if self.train_cfg.get('resume_training', False):
            try:
                checkpoint_dir = Path(paths_cfg['output_dir'])
                last_run = max([d for d in checkpoint_dir.iterdir() if d.is_dir()])
                last_model = last_run / 'best_model.pth'
                print(f"Resuming training from checkpoint: {last_model}")
                model.load_state_dict(torch.load(last_model, map_location=self.device))
                # Note: Resuming optimizer state and epoch count would be more robust.
            except (FileNotFoundError, ValueError):
                print("No valid checkpoint found. Starting training from scratch.")
        
        return model

    def _prepare_dataloaders(self) -> Tuple[DataLoader, DataLoader]:
        """Initializes and returns train/validation dataloaders."""
        data_cfg = self.config['data']
        base_dir = Path(self.config['paths']['base_dir'])
        final_samples_dir = base_dir / self.config['paths']['processed_data_dir']

        train_dataset = DataSetSumoSy(
            dataset_type='train',
            data_dir=final_samples_dir / 'train',
            num_samples=data_cfg['train']['num_samples'],
            window_width=self.config['model']['window_width'],
            horizon=self.config['model']['horizon'],
        )
        train_loader = DataLoader(train_dataset, batch_size=self.train_cfg['batch_size'], shuffle=True, collate_fn=traffnet_rl_collect_fn)

        val_dataset = DataSetSumoSy(
            dataset_type='val',
            data_dir=final_samples_dir / 'val',
            num_samples=data_cfg['val']['num_samples'],
            window_width=self.config['model']['window_width'],
            horizon=self.config['model']['horizon'],
        )
        val_loader = DataLoader(val_dataset, batch_size=self.train_cfg['batch_size'], shuffle=False, collate_fn=traffnet_rl_collect_fn)
        
        return train_loader, val_loader

    def run(self):
        """Executes the full training and validation loop."""
        train_loader, val_loader = self._prepare_dataloaders()
        min_val_loss = float('inf')

        print(f"\n--- Starting Main Training for {self.train_cfg['epochs']} Epochs ---")
        for epoch in range(self.start_epoch, self.train_cfg['epochs']):
            epoch_start_time = time.time()

            # Training epoch
            avg_train_loss, train_raw_losses = self._run_epoch(train_loader, is_train=True)
            
            # Update EMA for loss balancing
            self.loss_balancer.update_averages(epoch, train_raw_losses['flow'], train_raw_losses['wait'])

            # Validation epoch
            avg_val_loss, val_raw_losses = self._run_epoch(val_loader, is_train=False)

            # Logging
            log_msg = (
                f"[Epoch: {epoch+1:02d}] Time: {time.time() - epoch_start_time:.2f}s | "
                f"Train Loss (scaled): {avg_train_loss:.4f} | Val Loss (scaled): {avg_val_loss:.4f}\n"
                f"  Val Raw MSE -> Flow: {val_raw_losses['flow']:.4f}, Wait: {val_raw_losses['wait']:.4f}"
            )
            print(log_msg)
            with open(self.output_dir / 'log.txt', 'a') as f: f.write(log_msg + '\n')

            # Save model checkpoint
            if avg_val_loss < min_val_loss:
                print(f"Validation loss improved ({min_val_loss:.6f} -> {avg_val_loss:.6f}). Saving model...")
                min_val_loss = avg_val_loss
                torch.save(self.model.state_dict(), self.output_dir / 'best_model.pth')

    def _run_epoch(self, dataloader: DataLoader, is_train: bool) -> Tuple[float, dict]:
        """Runs a single epoch of training or validation."""
        self.model.train() if is_train else self.model.eval()
        
        total_scaled_loss = 0
        total_raw_flow_loss = 0
        total_raw_wait_loss = 0
        
        desc = "Train" if is_train else "Validate"
        pbar = tqdm(dataloader, desc=f"Epoch {self.start_epoch+1} [{desc}]")

        context = torch.enable_grad() if is_train else torch.no_grad()
        with context:
            for data in pbar:
                if is_train: self.optimizer.zero_grad()

                batch_graph, labels_flow, labels_wait = [d.to(self.device) for d in data]

                pred_flow, pred_wait, _, _ = self.model(batch_graph)
                
                loss_flow = self.criterion(pred_flow, labels_flow)
                loss_wait = self.criterion(pred_wait, labels_wait)

                total_raw_flow_loss += loss_flow.item()
                total_raw_wait_loss += loss_wait.item()

                scaled_loss = self.loss_balancer.scale_losses(loss_flow, loss_wait)
                total_scaled_loss += scaled_loss.item()
                
                if is_train:
                    scaled_loss.backward()
                    self.optimizer.step()

                pbar.set_postfix({'loss': scaled_loss.item()})
        
        avg_scaled_loss = total_scaled_loss / len(dataloader)
        avg_raw_losses = {
            'flow': total_raw_flow_loss / len(dataloader),
            'wait': total_raw_wait_loss / len(dataloader)
        }
        
        return avg_scaled_loss, avg_raw_losses
