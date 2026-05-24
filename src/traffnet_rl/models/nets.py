"""
nets.py

Contains neural network building blocks, like MLPs and normalization layers,
used by the main model architectures.
"""
import torch
from torch import nn

def get_norm_1d(norm_type: str, num_features: int) -> nn.Module:
    """
    Factory function for creating 1D normalization layers.

    Args:
        norm_type (str): Type of normalization ('batch', 'layer', or 'none').
        num_features (int): The number of features for the normalization layer.

    Returns:
        nn.Module: The requested normalization layer or an identity mapping.
    """
    if norm_type == 'batch':
        return nn.BatchNorm1d(num_features)
    elif norm_type == 'layer':
        return nn.LayerNorm(num_features)
    elif norm_type == 'none' or norm_type is None:
        return nn.Identity()
    else:
        raise ValueError(f"Unknown 1D normalization type: {norm_type}")


class MLP(nn.Module):
    """
    A standard Multi-Layer Perceptron (MLP).
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list,
        output_dim: int,
        activation: str = 'relu',
        norm: str = 'none',
        dropout_p: float = 0.0,
        weight_initializer: str = 'xavier_uniform',
        bias_initializer: str = 'zeros'
    ):
        super().__init__()
        
        if activation == 'relu':
            act_fn = nn.ReLU
        elif activation == 'tanh':
            act_fn = nn.Tanh
        elif activation == 'elu':
            act_fn = nn.ELU
        else:
            raise ValueError(f"Unknown activation function: {activation}")

        layers = []
        current_dim = input_dim
        
        # Hidden layers
        for h_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, h_dim))
            if norm != 'none':
                layers.append(get_norm_1d(norm, h_dim))
            layers.append(act_fn())
            if dropout_p > 0:
                layers.append(nn.Dropout(p=dropout_p))
            current_dim = h_dim
            
        # Output layer
        layers.append(nn.Linear(current_dim, output_dim))
        
        self.net = nn.Sequential(*layers)
        self.apply(lambda m: self._initialize_weights(m, weight_initializer, bias_initializer))

    def _initialize_weights(self, module, weight_initializer, bias_initializer):
        if isinstance(module, nn.Linear):
            # Weight initialization
            if weight_initializer == 'xavier_uniform':
                nn.init.xavier_uniform_(module.weight)
            elif weight_initializer == 'xavier_normal':
                nn.init.xavier_normal_(module.weight)
            elif weight_initializer == 'orthogonal':
                nn.init.orthogonal_(module.weight)
            else:
                pass # Default PyTorch initialization

            # Bias initialization
            if module.bias is not None:
                if bias_initializer == 'zeros':
                    nn.init.constant_(module.bias, 0)
                else:
                    pass # Default PyTorch initialization

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
