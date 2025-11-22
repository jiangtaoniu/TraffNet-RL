import torch.nn as nn
import dgl.function as fn

class SegmentToLightAggregator(nn.Module):
    """
    A direction-aware feature aggregator that collects information from road segments
    and passes it to traffic light nodes.

    Core Concept:
    This module constructs a feature vector for each traffic light node, where the
    vector is conceptually divided into multiple "slots," with each slot corresponding
    to a specific cardinal direction (e.g., East, South, West, North). The module's
    function is to accurately place features originating from incoming road segments
    (according to their relative direction to the traffic light) into their respective
    directional slots. Consequently, the aggregated feature vector for a traffic light
    encapsulates directionally disaggregated information from all its incoming segments.
    """
    def __init__(self, feat_dim=128, num_directions=4, device='cuda'):
        """
        Initializes the SegmentToLightAggregator.

        Args:
            feat_dim (int): The dimensionality of the input road segment feature vectors.
            num_directions (int): The total number of cardinal directions to consider for aggregation (default is 4: N, E, S, W).
            device (torch.device): The computing device (e.g., 'cuda' or 'cpu') on which the model will run.
        """
        super(SegmentToLightAggregator, self).__init__()
        self.feat_dim = feat_dim
        self.num_directions = num_directions
        self.device = device

    def forward(self, graph, segment_features):
        """
        Defines the forward pass for the aggregator.

        Args:
            graph (DGLGraph): A DGL graph containing 'segment' and 'light' nodes,
                              with an edge type 'control-' connecting segments to lights.
            segment_features (torch.Tensor): A tensor of features for all segment nodes,
                                            with shape `(num_segments, feat_dim)`.

        Returns:
            torch.Tensor: The aggregated feature tensor for traffic light nodes,
                          with shape `(num_lights, num_directions * feat_dim)`.
        """
        with graph.local_scope():
            graph = graph.to(self.device)
            graph.nodes['segment'].data['feat'] = segment_features.to(self.device)

            def message_func(edges):
                """
                Custom message function for edge message passing.
                The key technique here is utilizing broadcasting to place segment features
                into their corresponding directional "slots."
                - `direction_onehot` is a (N, 4) one-hot encoded tensor, e.g., [0, 1, 0, 0] for South.
                - `feat` is the (N, 128) segment feature tensor.
                - `feat.unsqueeze(1)` reshapes to (N, 1, 128).
                - `direction_onehot.unsqueeze(2)` reshapes to (N, 4, 1).
                - Their element-wise multiplication yields a (N, 4, 128) tensor, where only the
                  slot corresponding to the specific direction contains the segment features,
                  and other directional slots are zeros.
                """
                feat = edges.src['feat']
                direction_onehot = edges.data['directionID_onehot']
                feat_expanded = feat.unsqueeze(1) * direction_onehot.unsqueeze(2)
                return {'feat_expanded': feat_expanded}

            def reduce_func(nodes):
                """
                Custom reduction function that sums messages from different incoming segments
                for each traffic light node.
                The shape of `nodes.mailbox['feat_expanded']` is (num_lights, num_incoming_edges, num_directions, feat_dim).
                Summing along `dim=1` aggregates features for each direction across all incoming edges.
                """
                aggregated = nodes.mailbox['feat_expanded'].sum(dim=1)
                return {'agg_feat': aggregated}

            graph.update_all(message_func, reduce_func, etype='control-')

            light_feats = graph.nodes['light'].data['agg_feat']
            # Reshape the tensor from (num_lights, num_directions, feat_dim)
            # to (num_lights, num_directions * feat_dim) for a flattened feature vector per light.
            return light_feats.view(-1, self.num_directions * self.feat_dim)

class SegmentToLightModel(nn.Module):
    """
    A high-level model designed to propagate dynamic features from road segments
    to traffic light nodes.

    This model acts as a wrapper, internally utilizing the `SegmentToLightAggregator`
    to perform the core, direction-aware aggregation logic. Its primary objective
    is to provide a rich and structured representation of traffic light states,
    which can then be fed into downstream models such as reinforcement learning agents.
    """
    def __init__(self, device, feat_dim=128):
        super(SegmentToLightModel, self).__init__()
        self.device = device
        self.aggregator = SegmentToLightAggregator(feat_dim=feat_dim, device=self.device)

    def to(self, device):
        """
        Moves the model and all its submodules to the specified computing device.

        Args:
            device (torch.device): The target device (e.g., 'cuda' or 'cpu').

        Returns:
            SegmentToLightModel: The model instance moved to the specified device.
        """
        self.device = device
        super().to(device)
        self.aggregator.to(device)
        return self

    def forward(self, graph, feat, segmentDirectionOfLight):
        """
        Defines the forward pass for the SegmentToLightModel.

        Args:
            graph (DGLGraph): A DGL graph containing 'segment' to 'light' connections.
            feat (tuple): A tuple containing (source_node_features, target_node_features).
                          - `source_node_features` (`feat_src`): Features of the source nodes (segments).
                          - `target_node_features` (`light_onehot_feature`): Original features of the
                                                                            target nodes (lights) (currently not used).
            segmentDirectionOfLight (torch.Tensor): Directional information of segments relative to lights (currently not used).

        Returns:
            torch.Tensor: The updated, aggregated features for all traffic light nodes.
        """
        # Note: The current implementation primarily utilizes features from the source nodes (segments).
        feat_src, _ = feat
        return self.aggregator(graph, feat_src)
