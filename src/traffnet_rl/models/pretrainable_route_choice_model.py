import torch.nn as nn
import torch
import dgl

from traffnet_rl.models.intra_path_model import InnerPathModel
from traffnet_rl.models.route_learning_model import RouteLearningModel


class PretrainRouteLearningModel(nn.Module):
    """
    A pre-training model for route learning, integrating path embedding with route selection
    and traffic assignment capabilities.

    Purpose:
    This model serves as a comprehensive framework for learning representations of paths
    (sequences of segments and traffic lights) and subsequently using these representations
    to predict path-level traffic flow. It combines a recurrent neural network (`InnerPathModel`)
    to encode path sequences into dense embeddings and a graph neural network (`RouteLearningModel`)
    to model OD demand distribution across paths.

    Components:
    -   `InnerPathModel`: Processes the sequence of segment and traffic light IDs and their
                         associated features within a path to generate a fixed-size path embedding.
    -   `RouteLearningModel`: Takes these path embeddings and OD demand to predict path-level
                              traffic flow.
    """
    def __init__(self, pathMaxLength: int, num_segments: int, segmentLightIDEmbedding_dim: int = 48, pathSegmentLightFeat_dim: int = 8):
        """
        Initializes the PretrainRouteLearningModel.

        Args:
            pathMaxLength (int): The maximum possible length of any path (sequence of segments and lights).
            num_segments (int): The total number of unique road segments in the network.
            segmentLightIDEmbedding_dim (int): The dimensionality of the embedding for segment and traffic light IDs.
            pathSegmentLightFeat_dim (int): The dimensionality of the additional features associated with each
                                            segment/light element within a path sequence.
        """
        super(PretrainRouteLearningModel, self).__init__()
        self.pathMaxLength = pathMaxLength
        self.num_segments = num_segments
        
        # Embedding layer for individual segment and traffic light IDs.
        # num_segments + 1 is used to accommodate both segment IDs and traffic light IDs,
        # assuming traffic light IDs are mapped after segment IDs.
        self.embedding = nn.Embedding(num_embeddings=num_segments + 1,
                                      embedding_dim=segmentLightIDEmbedding_dim)

        # InnerPathModel processes path sequences to generate path-level embeddings.
        self.InnerPathModel = InnerPathModel(seq_dim=segmentLightIDEmbedding_dim + pathSegmentLightFeat_dim,
                                             hidden_size=280,
                                             num_layers=2,
                                             pathMaxLength_SegmentLight=self.pathMaxLength)

        # RouteLearningModel uses the path embeddings and OD demand to predict path flows.
        self.RouteLearningModel = RouteLearningModel(in_feats=280 * 2, # Input features for GAT: 2 * hidden_size from InnerPathModel (bidirectional)
                                                     out_feats=1024,
                                                     num_heads=2,
                                                     pathMaxLength_SegmentLight=self.pathMaxLength)

    def forward(self, batch_graph: dgl.DGLGraph):
        """
        Defines the forward pass for the PretrainRouteLearningModel.

        Args:
            batch_graph (dgl.DGLGraph): A batched DGL heterogeneous graph containing path, segment,
                                        and light nodes, along with their features.

        Returns:
            tuple: A tuple containing (predFlow, selectProb) from the RouteLearningModel.
                   `predFlow` is the predicted traffic flow for each path, and `selectProb`
                   is the path selection probability (logits before softmax).
        """
        # Extract the sequence of segment and light IDs for each path from the 'path' nodes.
        # Shape: (num_paths, max_path_length_with_lights)
        segmentLightIDOfPath = batch_graph.nodes['path'].data['segmentLightId']
        segmentLightIDOfPath = segmentLightIDOfPath.squeeze(dim=-1).to(torch.int64)
        
        # Calculate the actual (non-padded) lengths of each path sequence.
        lengths = torch.count_nonzero(segmentLightIDOfPath, dim=1).float()
        
        # Embed the segment and light IDs.
        # Shape: (num_paths, max_path_length_with_lights, segmentLightIDEmbedding_dim)
        pathSegmentLightIDEmbedding = self.embedding(segmentLightIDOfPath)

        # Concatenate the ID embeddings with the original path segment/light features.
        # The InnerPathModel (likely a Bi-GRU) will then process this combined sequence.
        # pathedgeFeat shape: (num_paths, max_path_length_with_lights, pathSegmentLightFeat_dim)
        pathedgeFeat = batch_graph.nodes['path'].data['pathSegmentLightFeat']
        
        # pathInputEmbedding shape: (num_paths, max_path_length_with_lights, segmentLightIDEmbedding_dim + pathSegmentLightFeat_dim)
        pathInputEmbedding = torch.cat([pathSegmentLightIDEmbedding, pathedgeFeat], dim=2)
        
        # Generate a fixed-size embedding for each path using the InnerPathModel (e.g., GRU).
        # pathEmbedding shape: (num_paths, hidden_size * num_directions)
        pathEmbedding = self.InnerPathModel(pathInputEmbedding, lengths)

        # Store the learned path embeddings as node data for 'path' nodes in the graph.
        batch_graph.nodes['path'].data['embedding_segmentLight'] = pathEmbedding

        # Pass the graph with updated path embeddings to the RouteLearningModel
        # to predict path flows and selection probabilities.
        predFlow, selectProb = self.RouteLearningModel(batch_graph)
        return predFlow, selectProb
