import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class InnerPathModel(nn.Module):
    """
    路径内部特征提取模型。

    本模块旨在将一条路径视为一个节点序列（例如，路段-信号灯-路段-...），
    并使用一个双向GRU（Bidirectional GRU）来捕获该序列内部的上下文依赖关系。
    它能够处理一个批次中不同长度的路径序列。
    """
    def __init__(self,
                 seq_dim,
                 hidden_size,
                 num_layers,
                 pathMaxLength_SegmentLight):
        """
        初始化InnerPathModel。

        Args:
            seq_dim (int): 输入序列中每个元素的特征维度。
            hidden_size (int): GRU的隐藏层维度。
            num_layers (int): GRU的层数。
            pathMaxLength_SegmentLight (int): 预设的路径最大长度，用于输出填充。
        """
        super(InnerPathModel, self).__init__()
        self.in_size = seq_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.pathMaxLength_SegmentLight = pathMaxLength_SegmentLight

        self.gru = nn.GRU(input_size=seq_dim,
                          hidden_size=hidden_size,
                          num_layers=num_layers,
                          batch_first=True,  # 输入和输出张量的第一维是batch_size
                          bias=True,
                          bidirectional=True)  # 使用双向GRU以捕获前后文信息

    def forward(self, seq, lengths):
        """
        模型的前向传播。

        Args:
            seq (Tensor): 输入的路径序列张量，形状为 (batch_size, seq_len, input_dim)。
                          注意：这是一个经过填充（padding）的批次。
            lengths (Tensor): 一个包含批次中每个序列实际长度的张量。

        Returns:
            Tensor: GRU的输出序列，每个节点的特征都融合了其在路径中的上下文信息。
                    形状为 (batch_size, seq_len, 2 * hidden_size)。
        """
        # 为了高效处理不同长度的序列并避免在填充部分进行无效计算，
        # 我们使用pack_padded_sequence将批次数据“压紧”。
        package = pack_padded_sequence(seq, lengths.cpu(), batch_first=True, enforce_sorted=False)
        
        # 将打包后的序列送入GRU。
        results, _ = self.gru(package)
        
        # 使用pad_packed_sequence将GRU的输出序列“解压”并填充回原始的序列长度，
        # 以便进行后续的批次操作。
        outputs, lens = pad_packed_sequence(results,
                                            batch_first=True, total_length=seq.shape[1])
        return outputs
