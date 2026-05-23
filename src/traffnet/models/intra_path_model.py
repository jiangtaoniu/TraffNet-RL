import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class InnerPathModel(nn.Module):
    """
    Intra-path feature extraction model.

    This module treats a path as a sequence of nodes (e.g., segment-traffic light-segment-...),
    and uses a Bidirectional GRU to capture the contextual dependencies within the sequence.
    It can handle path sequences of varying lengths in a batch.
    """
    def __init__(self,
                 seq_dim,
                 hidden_size,
                 num_layers,
                 pathMaxLength_SegmentLight):
        """
        Initialize InnerPathModel.

        Args:
            seq_dim (int): Feature dimension of each element in the input sequence.
            hidden_size (int): Hidden layer size of the GRU.
            num_layers (int): Number of GRU layers.
            pathMaxLength_SegmentLight (int): Maximum path length for output padding.
        """
        super(InnerPathModel, self).__init__()
        self.in_size = seq_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.pathMaxLength_SegmentLight = pathMaxLength_SegmentLight

        self.gru = nn.GRU(input_size=seq_dim,
                          hidden_size=hidden_size,
                          num_layers=num_layers,
                          batch_first=True,  # The first dimension of input and output tensors is batch_size
                          bias=True,
                          bidirectional=True)  # Use bidirectional GRU to capture forward and backward context

    def forward(self, seq, lengths):
        """
        Forward propagation of the model.

        Args:
            seq (Tensor): Input path sequence tensor of shape (batch_size, seq_len, input_dim).
                          Note: This is a padded batch.
            lengths (Tensor): Tensor containing the actual length of each sequence in the batch.

        Returns:
            Tensor: GRU output sequence where each node's features are fused with its context in the path.
                    Shape is (batch_size, seq_len, 2 * hidden_size).
        """
        # To efficiently handle sequences of different lengths and avoid invalid computations
        # on the padded parts, we use pack_padded_sequence to "pack" the batch data.
        package = pack_padded_sequence(seq, lengths.cpu(), batch_first=True, enforce_sorted=False)

        # Feed the packed sequence into the GRU.
        results, _ = self.gru(package)

        # Use pad_packed_sequence to "unpack" the GRU output sequence and pad it back
        # to the original sequence length for subsequent batch operations.
        outputs, lens = pad_packed_sequence(results,
                                            batch_first=True, total_length=seq.shape[1])
        return outputs
