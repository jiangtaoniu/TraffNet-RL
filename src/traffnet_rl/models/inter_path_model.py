import torch.nn as nn
from dgl.utils import expand_as_pair
import dgl.function as fn
import dgl
import torch

class MessageFunc(nn.Module):
    """
    A custom, order-aware message function designed for DGL's message passing framework.

    Purpose:
    While standard message passing typically uses the full feature set of source nodes,
    this module implements a more sophisticated mechanism. It dynamically and selectively
    extracts features from specific positions within the source node's feature sequence,
    based on the `orderInfo` (sequential order information) stored on each edge. This
    allows for fine-grained message construction tailored to the path context.
    """
    def __init__(self, orderInfo: torch.Tensor):
        """
        Initializes the MessageFunc.

        Args:
            orderInfo (torch.Tensor): A tensor containing sequential order information for edges,
                                      used for indexing into source node feature sequences.
        """
        super(MessageFunc, self).__init__()
        self.orderInfo = orderInfo

    def getMessageFun(self, feat_src: torch.Tensor, orderInfo: torch.Tensor) -> torch.Tensor:
        """
        Constructs messages by selectively extracting features from source node feature
        sequences based on `orderInfo`.

        Args:
            feat_src (torch.Tensor): The feature tensor of source nodes, typically with shape
                                     `(num_edges, seq_len, feat_dim)` when unbatched, or
                                     `(batch_size * num_edges_per_graph, seq_len, feat_dim)` when batched.
            orderInfo (torch.Tensor): The sequential order index corresponding to each edge.

        Returns:
            torch.Tensor: The constructed message tensor, containing features selected
                          according to the `orderInfo`.
        """
        # Unbind the batched tensors into a list for processing with map.
        unbind_feat_src = torch.unbind(feat_src)
        unbind_orderInfo = torch.unbind(orderInfo)
        
        # For each edge in the batch, use its `orderInfo` as an index to select
        # a specific feature from the corresponding source node's feature sequence.
        messageList = list(
            map(lambda x: torch.index_select(input=x[0], dim=0, index=x[1].squeeze(0)), # Squeeze orderInfo to make it 1D
                tuple(zip(unbind_feat_src, unbind_orderInfo)))
        )
        # Stack the collected messages and reshape to the expected mailbox format.
        mailboxInfo = torch.stack(messageList).view(-1, feat_src.shape[2])
        return mailboxInfo

    def forward(self, edges):
        """
        DGL's message function interface.

        Args:
            edges (DGL.EdgeBatch): A batch of edges for which to generate messages.

        Returns:
            dict: A dictionary containing the message 'm', which is the masked
                  source node feature multiplied by the edge weight.
        """
        # Retrieve the sequential features of the source nodes (paths).
        feat_src = edges.src['pathEmbedding_segment']
        # Mask and select specific features from the source feature sequence using the custom function.
        mask_node_feat = self.getMessageFun(feat_src=feat_src, orderInfo=self.orderInfo)
        
        # Multiply the constructed message by the edge weight (which represents predicted path flow).
        return {'m': mask_node_feat * edges.data['_edge_weight']}

class InterPathModel(nn.Module):
    """
    Inter-Path Information Aggregation Model (Path-to-Segment Aggregation).

    Core Functionality:
    The primary role of this module is to aggregate learned path-level information
    onto the road segment nodes that these paths traverse. This is a crucial step
    that transforms diffuse path-centric information into a concentrated, segment-centric
    state representation.

    Mechanism:
    It implements a **weighted aggregation mechanism based on predicted traffic flow**.
    The message passing from `path` nodes to `segment` nodes is weighted by the
    `predPathFlow` (predicted path flow) values obtained from the `RouteLearningModel`.
    This implies that when updating a segment's state, the model gives higher
    consideration to the influence of paths that are predicted to carry more traffic.
    """
    def __init__(self):
        super(InterPathModel, self).__init__()
        # Allow zero in-degree nodes in message passing, as some segments might not
        # be part of any predicted path flow in a specific batch or simulation snapshot.
        self._allow_zero_in_degree = True

    def forward(self, graph: dgl.DGLGraph, feat: tuple, orderInfo: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass for aggregating path information onto segments.

        Args:
            graph (dgl.DGLGraph): A DGL graph specifically representing 'path' to 'segment'
                                  connections (e.g., a bipartite graph or a subgraph).
            feat (tuple): A tuple containing (feat_src, feat_dst) for message passing.
                          - `feat_src`: Features of the source nodes (paths).
                          - `feat_dst`: Features of the destination nodes (segments).
            orderInfo (torch.Tensor): Edge-wise sequential order information, passed to the `MessageFunc`.

        Returns:
            torch.Tensor: The updated (aggregated) features for all target nodes (segments).
        """
        with graph.local_scope():
            # Crucial step: Assign the predicted path flow ('predPathFlow') as edge weights.
            # This ensures that messages from paths with higher predicted flow contribute
            # more significantly to the segment's aggregated feature.
            graph.apply_edges(fn.copy_u(u='predPathFlow', out='_edge_weight'))
            
            # Instantiate the custom message function, which uses 'orderInfo' to selectively
            # extract features from the source node's feature sequence.
            aggregate_fn = MessageFunc(orderInfo=orderInfo)
            
            # Expand the input features into source and destination pairs, as required by DGL.
            feat_src, feat_dst = expand_as_pair(feat, graph)
            
            # DGL's `update_all` function executes message generation (by `aggregate_fn`)
            # and message aggregation (by `fn.sum`).
            # 'm' is the key for the generated message, and 'h' is the key for the aggregated node features.
            graph.update_all(aggregate_fn, fn.sum(msg='m', out='h'))
            
            rst = graph.dstdata['h']
            return rst
