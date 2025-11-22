import torch
import torch.nn as nn
import torch.nn.functional as F

class TemperalGRU_sumosy(nn.Module):
    """
    A GRU-based temporal prediction model for traffic network features.

    Purpose:
    This model takes a sequence of features for all road segments within a given
    `window_width` of historical timesteps as input. It then predicts future features
    (e.g., traffic flow or waiting time) for these same segments over a specified `horizon`.

    Core Design Philosophy:
    -   At each timestep, features from all road segments within a geographical region
        are "flattened" into a single, long vector, treating the entire instantaneous
        state of the road network as a monolithic input.
    -   A seq2seq-like strategy is employed, where zero-padding is appended to the
        input sequence. This guides the GRU to generate a future prediction sequence
        of length `horizon`.
    """
    def __init__(self,
                 in_size: int,
                 hidden_size: int,
                 num_layers: int,
                 window_width: int,
                 batch_size: int,
                 edge_num: int, # Renamed from edge_num to num_segments for clarity in context
                 horizon: int,
                 device: torch.device
                 ):
        """
        Initializes the TemperalGRU_sumosy model.

        Args:
            in_size (int): The input feature dimensionality for a single segment at a single timestep.
            hidden_size (int): The dimensionality of the GRU's hidden state.
            num_layers (int): The number of recurrent layers in the GRU.
            window_width (int): The length of the input historical time window.
            batch_size (int): The batch size.
            edge_num (int): The total number of road segments (edges) in the graph.
            horizon (int): The length of the future time window for prediction.
            device (torch.device): The computing device (e.g., 'cuda' or 'cpu') for model execution.
        """
        super(TemperalGRU_sumosy, self).__init__()
        self.in_size = in_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.window_width = window_width
        self.batch_size = batch_size
        self.edge_num = edge_num # Renamed from edge_num to num_segments for clarity in context
        self.horizon = horizon
        self.device = device

        # The GRU's input dimension is (individual segment feature dimension * total number of segments),
        # as features from all segments at each timestep are concatenated into a single long vector.
        self.gru = nn.GRU(input_size=self.in_size * self.edge_num,
                          hidden_size=hidden_size,
                          num_layers=num_layers,
                          batch_first=True).to(device)

        # The final prediction layer maps the GRU's hidden state back to the predicted values
        # for all segments at each future timestep.
        self.pred = nn.Sequential(
                nn.Linear(hidden_size, 32),
                nn.ReLU(),
                nn.Linear(32, self.edge_num)
            ).to(device)
        
        # A parallel linear transformation branch used for residual connection.
        self.linear_trans = nn.Linear(in_features=hidden_size,
                                      out_features=self.edge_num,
                                      bias=False).to(device)

    def to(self, device):
        """
        Overrides the default `to` method to ensure all submodules are correctly
        moved to the specified computing device.

        Args:
            device (torch.device): The target device (e.g., 'cuda' or 'cpu').

        Returns:
            TemperalGRU_sumosy: The model instance, with all its components moved to the specified device.
        """
        self.device = device
        super().to(device)
        self.gru.to(device)
        self.pred.to(device)
        self.linear_trans.to(device)
        return self

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass of the temporal GRU model.

        Args:
            seq (torch.Tensor): The input sequence of segment features, with shape
                                `(batch_size, window_width, edge_num, in_size)`.

        Returns:
            torch.Tensor: The predicted values for the future `horizon` timesteps,
                          with shape `(batch_size, horizon, edge_num)`.
        """
        # Step 1: Reshape the input. At each timestep, concatenate features from all segments
        # into a single long vector.
        # Shape change: (B, W, E, F) -> (B, W, E * F), where B=batch, W=window, E=edge_num, F=in_size.
        seq = seq.reshape(-1, self.window_width, self.in_size * self.edge_num)
        
        # Step 2: Pad the input sequence to achieve a Seq2Seq effect.
        # Append `horizon - 1` timesteps of zero-padding to the end of the input sequence.
        # This provides enough "decoding" timesteps for the GRU to generate an output
        # sequence of length `horizon`.
        pad = torch.zeros(seq.shape[0], self.horizon - 1, seq.shape[-1]).to(self.device)
        pad_seq = torch.hstack((seq, pad))
        
        # Step 3: Encode the temporal sequence using the GRU.
        all_out, _ = self.gru(pad_seq)
        
        # Step 4: Extract the prediction sequence.
        # The GRU's output `all_out` contains hidden states for all timesteps. We extract
        # the output corresponding to the last `horizon` timesteps, which are our future predictions.
        out = all_out[:, -self.horizon:, :].to(self.device)
        
        # Step 5: Perform final prediction through a fully connected layer and apply a residual connection.
        pred_out = self.pred(out)
        pred_out = pred_out.view(-1, self.horizon, self.edge_num)
        # Apply a parallel linear transformation for the residual connection.
        wx = self.linear_trans(out)
        
        # The residual connection helps the model more easily learn identity mappings,
        # which can stabilize the training process.
        res_out = F.relu(pred_out + wx)
        
        return res_out
