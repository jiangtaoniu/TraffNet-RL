import torch.nn as nn
import torch
import dgl

from TraffNetWithLights.model.InnerPathModel import InnerPathModel
from TraffNetWithLights.model.InterPathModel import InterPathModel
from TraffNetWithLights.model.RouteLearningModel import RouteLearningModel
from TraffNetWithLights.model.TemperalGRU_sumosy import TemperalGRU_sumosy
from TraffNetWithLights.model.SgementToLightModel import SegmentToLightModel


class PredTraffModel_sumosy(nn.Module):
    """
    Core implementation of the TraffNet prediction model.

    Purpose:
    This model is designed for comprehensive traffic prediction by learning spatio-temporal
    dependencies within the traffic road network. It performs a joint prediction of future
    road segment traffic flow and waiting times. Its architecture is a multi-stage,
    hierarchical graph neural network integrating several specialized modules:

    Architecture Stages:
    1.  **Path Representation Learning (`InnerPathModel`)**: Each "path" in the network is
        treated as a sequence. An RNN (e.g., LSTM/GRU) learns the internal sequential
        features of the path, yielding a dense vector representation for each path.
    2.  **Path Flow Prediction (`RouteLearningModel`)**: Utilizing the learned path
        representations, an attention mechanism predicts the traffic flow on each path.
    3.  **Segment Representation Learning (`InterPathModel`)**: Information from path-level
        representations is aggregated onto segment nodes via a metapath-defined graph,
        learning a comprehensive feature set for each road segment.
    4.  **Temporal Prediction (`TemperalGRU_sumosy`)**: The time series of segment-level features
        are fed into two independent GRU networks to predict future traffic flow and waiting
        times over a specified horizon.
    5.  **Traffic Light Feature Generation (`SegmentToLightModel`)**: The learned segment
        features are passed to downstream traffic light nodes, providing rich, structured
        state information for reinforcement learning agents or other control mechanisms.
    """
    def __init__(self, pathMaxLength_SegmentLight: int, pathMaxLength_Segment: int, num_segmentLight: int, num_segments: int, window_width: int,
                 batch_size: int,
                 horizon: int,
                 segmentLightIDEmbedding_dim: int = 48,
                 pathSegmentLightFeat_dim: int = 8,
                 device: torch.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")):
        """
        Initializes the PredTraffModel_sumosy.

        Args:
            pathMaxLength_SegmentLight (int): Maximum length of the "path" sequence including both
                                              segment and traffic light nodes.
            pathMaxLength_Segment (int): Maximum length of the "path" sequence including only
                                         segment nodes.
            num_segmentLight (int): Total number of unique segment and traffic light nodes,
                                    used for the embedding layer.
            num_segments (int): Total number of unique road segment nodes.
            window_width (int): Length of the input historical time window.
            batch_size (int): Batch size used for training/inference.
            horizon (int): Length of the future time window for prediction.
            segmentLightIDEmbedding_dim (int): Dimensionality of the embedding for segment and
                                               traffic light IDs.
            pathSegmentLightFeat_dim (int): Dimensionality of the additional raw features for
                                            each node element within a path sequence.
            device (torch.device): The computing device (e.g., 'cuda' or 'cpu') for model execution.
        """
        super(PredTraffModel_sumosy, self).__init__()
        self.pathMaxLength_SegmentLight = pathMaxLength_SegmentLight
        self.pathMaxLength_Segment = pathMaxLength_Segment
        self.num_segmentLight = num_segmentLight
        self.num_segments = num_segments
        self.window_width = window_width
        self.horizon = horizon
        self.batch_size = batch_size
        self.device = device

        # Embedding layer to convert discrete segment/traffic light IDs into dense vectors.
        self.embedding = nn.Embedding(num_embeddings=num_segmentLight + 1,
                                      embedding_dim=segmentLightIDEmbedding_dim).to(self.device)

        # Module 1: Inner Path Temporal Feature Extractor (e.g., using LSTM or GRU).
        # Processes the sequence of embedded path elements to generate a path-level representation.
        self.InnerPathModel = InnerPathModel(seq_dim=segmentLightIDEmbedding_dim + pathSegmentLightFeat_dim,
                                             hidden_size=64,
                                             num_layers=2,
                                             pathMaxLength_SegmentLight=self.pathMaxLength_SegmentLight).to(self.device)

        # Module 2: Path Flow Predictor, likely based on a Graph Attention Network (GAT).
        # Predicts traffic flow for each path using learned path representations.
        self.RouteLearningModel = RouteLearningModel(in_feats=128,  # 64 * 2 from bidirectional RNN output in InnerPathModel.
                                                     out_feats=64,
                                                     num_heads=2,
                                                     pathMaxLength_SegmentLight=self.pathMaxLength_SegmentLight).to(self.device)

        # Module 3: Inter-Path Information Aggregator, propagating path information to segments.
        # Aggregates information from paths onto segment nodes.
        self.interPathModel = InterPathModel().to(self.device)

        # Module 4a: Temporal model for traffic flow prediction.
        # Uses a GRU to predict future traffic flow time series.
        self.gru_flow = TemperalGRU_sumosy(in_size=128,  # 64 * 2 from interPathModel output.
                                           hidden_size=64,
                                           num_layers=2,
                                           window_width=self.window_width,
                                           batch_size=self.batch_size,
                                           edge_num=self.num_segments,
                                           horizon=self.horizon,
                                           device=self.device).to(self.device)

        # Module 4b: Temporal model for waiting time prediction.
        # Uses another GRU to predict future average waiting time time series.
        self.gru_waiting_time = TemperalGRU_sumosy(in_size=128,  # 64 * 2 from interPathModel output.
                                                   hidden_size=64,
                                                   num_layers=2,
                                                   window_width=self.window_width,
                                                   batch_size=self.batch_size,
                                                   edge_num=self.num_segments,
                                                   horizon=self.horizon,
                                                   device=self.device).to(self.device)

        # Module 5: Model for passing segment information to traffic light nodes.
        # Generates structured traffic light states for downstream tasks like RL.
        self.segmentToLightModel = SegmentToLightModel(device=self.device).to(self.device)

    def to(self, device):
        """
        Overrides the default `to` method to ensure all submodules and any device-specific
        tensors are correctly moved to the specified computing device.

        Args:
            device (torch.device): The target device (e.g., 'cuda' or 'cpu').

        Returns:
            PredTraffModel_sumosy: The model instance, with all its components moved to the specified device.
        """
        self.device = device
        super().to(device)
        self.embedding.to(device)
        self.InnerPathModel.to(device)
        self.RouteLearningModel.to(device)
        self.interPathModel.to(device)
        self.gru_flow.to(device)
        self.gru_waiting_time.to(device)
        self.segmentToLightModel.to(device)
        return self

    def forward(self, batch_graph: dgl.DGLGraph):
        """
        Defines the forward pass of the multi-stage traffic prediction model.

        Args:
            batch_graph (dgl.DGLGraph): A batched DGL heterogeneous graph containing
                                        all necessary node and edge features for the current time window.

        Returns:
            tuple: A tuple containing:
                - predSegmentFlow (torch.Tensor): Predicted future segment flow.
                - predSegmentWaitingTime (torch.Tensor): Predicted future segment waiting time.
                - pathFlow (torch.Tensor): True path flow (for loss calculation or analysis).
                - lightFeaturesFromSegments (torch.Tensor): Aggregated features for traffic light nodes.
        """
        # --- Step 1: Path Representation Learning (InnerPathModel) ---
        # Extract the sequence of segment/light IDs for each path and convert them into embeddings.
        segmentLightIDOfPath = batch_graph.nodes['path'].data['segmentLightId'].squeeze(dim=-1).to(torch.int64)
        pathLengths_segmentLight = torch.count_nonzero(segmentLightIDOfPath, dim=1).float()
        pathSegmentLightIDEmbedding = self.embedding(segmentLightIDOfPath).to(self.device)

        # Concatenate the ID embeddings with the original raw features for each element in the path.
        pathedgeFeat = batch_graph.nodes['path'].data['pathSegmentLightFeat'].to(self.device)
        pathInputEmbedding = torch.cat([pathSegmentLightIDEmbedding, pathedgeFeat], dim=2).to(self.device)
        
        # Process the input sequence using InnerPathModel (e.g., Bi-GRU) to capture
        # internal temporal dependencies and generate a fixed-size representation for each path.
        pathEmbedding_segmentLight = self.InnerPathModel(pathInputEmbedding, pathLengths_segmentLight).to(self.device)
        batch_graph.nodes['path'].data['embedding_segmentLight'] = pathEmbedding_segmentLight

        # --- Step 2: Path Flow Prediction (RouteLearningModel) ---
        # Based on the learned path representations, predict the traffic flow on each path.
        predPathFlow, _ = self.RouteLearningModel(batch_graph)
        batch_graph.nodes['path'].data['predPathFlow'] = predPathFlow
        pathFlow = batch_graph.nodes['path'].data['pathNum'] # Actual path flow (ground truth for loss or analysis).

        # --- Step 3: Segment Representation Learning (InterPathModel) ---
        # Define a subgraph focusing on "path" to "segment" relations for information propagation.
        G_predict = dgl.metapath_reachable_graph(batch_graph, ['pass+'])
        orderInfo = batch_graph.edges['pass+'].data['orderInfo']
        edge_feats = batch_graph.nodes['segment'].data['minmax_feature_Segment'].float()

        # Extract the segment-related part from the path embeddings.
        # This assumes segments and lights alternate or have specific indexing within pathMaxLength_SegmentLight.
        segment_indices = torch.arange(0, pathEmbedding_segmentLight.size(1), step=2)
        pathEmbedding_segment = pathEmbedding_segmentLight[:, segment_indices, :]
        pathEmbedding_segment = pathEmbedding_segment[:, :self.pathMaxLength_Segment, :]
        G_predict.nodes['path'].data['pathEmbedding_segment'] = pathEmbedding_segment

        # InterPathModel aggregates information from all paths passing through a segment
        # onto that segment's node, generating comprehensive segment features.
        segmentFeat = self.interPathModel(graph=G_predict,
                                          feat=(pathEmbedding_segment, edge_feats),
                                          orderInfo=orderInfo).to(self.device)

        # --- Step 4: Temporal Prediction of Future Traffic States (TemperalGRU_sumosy) ---
        # The learned time-series segment features (`segmentFeat`) are fed into two separate GRU networks.
        # One GRU predicts future traffic flow for the next `horizon` timesteps.
        predSegmentFlow = self.gru_flow(segmentFeat).to(self.device)
        # The other GRU predicts future average waiting time for the next `horizon` timesteps.
        predSegmentWaitingTime = self.gru_waiting_time(segmentFeat).to(self.device)

        # --- Step 5: Traffic Light Feature Generation for Downstream Tasks (SegmentToLightModel) ---
        # This step is crucial for providing state information to reinforcement learning agents.
        # Construct a subgraph focusing on "segment" to "light" connections.
        G_segment2Light = batch_graph.edge_type_subgraph(['control-'])
        light_onehot_feature = batch_graph.nodes['light'].data['onehot_feature']
        segmentDirectionIDOfLight = batch_graph.edges['control-'].data['directionID']
        # Set `segmentFeat` as source data (`srcdata`) for message passing from segments to lights.
        G_segment2Light.srcdata['segmentFeat'] = segmentFeat

        # SegmentToLightModel aggregates features from incoming segments onto their associated traffic light nodes.
        self.segmentToLightModel.device = self.device
        lightFeaturesFromSegments = self.segmentToLightModel(graph=G_segment2Light,
                                                             feat=(segmentFeat, light_onehot_feature),
                                                             segmentDirectionOfLight=segmentDirectionIDOfLight).to(self.device)

        return predSegmentFlow, predSegmentWaitingTime, pathFlow, lightFeaturesFromSegments
