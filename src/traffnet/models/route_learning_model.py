import torch.nn as nn
import dgl.nn.pytorch as dglnn
import dgl
import torch
import dgl.function as fn
from dgl.nn.functional import edge_softmax

class od2PathNumModel(nn.Module):
    """
    A custom message passing module designed to calculate path-level traffic flow
    based on Origin-Destination (OD) demand and learned path selection probabilities.

    Core Logic:
    For a given OD pair, this module considers all available alternative paths.
    It applies an `edge_softmax` operation across these alternative paths, transforming
    a "selection score" into a "selection probability." Subsequently, the total demand
    from the OD pair (`odNum`) is distributed among its constituent paths according
    to these calculated probabilities, resulting in an estimated traffic flow for each path.
    """
    def __init__(self):
        super(od2PathNumModel, self).__init__()

    def forward(self, graph, get_selectPro=False):
        """
        Defines the forward pass for the OD-to-Path flow calculation.

        Args:
            graph (DGLGraph): A bipartite graph containing 'od' and 'path' nodes,
                              along with 'select-' (path to OD) and 'select+' (OD to path)
                              edge relationships. This graph typically represents the
                              many-to-many mapping between OD pairs and available paths.
            get_selectPro (bool): If True, the calculated path selection probabilities
                                  are also returned.

        Returns:
            torch.Tensor or (torch.Tensor, torch.Tensor):
                - If `get_selectPro` is False, returns a tensor of predicted traffic flow
                  for each path.
                - If `get_selectPro` is True, returns a tuple (predicted_flow_per_path, selection_probabilities).
        """
        with graph.local_scope():
            # Copy 'gatEmb' features (which represent path selection scores/logits) from 'path' nodes to the incoming edges ('select-').
            graph.apply_edges(fn.copy_u(u='gatEmb', out='he'), etype='select-')

            # The crucial step: Apply `edge_softmax` on the 'select-' edges.
            # This operation normalizes the path selection scores for each OD node
            # across all its outgoing paths, ensuring that the probabilities sum to 1
            # for each set of alternative paths originating from a single OD pair.
            selectProb = edge_softmax(graph, {'select-': graph.edges['select-'].data['he']})

            # Store the computed selection probabilities on the 'select+' edges.
            graph.edges['select+'].data['selectProb'] = selectProb

            # Perform message passing:
            # - For 'select+' edges (from 'od' to 'path'):
            #   - Multiply the OD node's demand (`odNum`) by the edge's selection probability (`selectProb`).
            #   - Sum these messages (`m`) at the target 'path' nodes to calculate the total
            #     traffic flow assigned to each path (`od2PathNum`).
            graph.multi_update_all(
                {'select+': (fn.u_mul_e('odNum', 'selectProb', 'm'), fn.sum('m', 'od2PathNum'))},
                'sum'
            )
            
            rst = graph.nodes['path'].data['od2PathNum']

            if get_selectPro:
                return rst, selectProb
            else:
                return rst


class RouteLearningModel(nn.Module):
    """
    A comprehensive model for route selection and traffic assignment in a heterogeneous graph.

    This model's core task is to predict how traffic demand (Origin-Destination demand)
    is distributed across multiple available paths. It accomplishes this through a two-stage process:
    1.  **Path Score Learning**: Initially, a Graph Attention Network (GAT) is employed to
        learn a "attractiveness" or "selection" score (logit) for each path. This score
        integrates the path's intrinsic topological and feature information.
    2.  **Traffic Assignment**: Subsequently, the internal `od2PathNumModel` module is
        utilized to convert these learned scores into selection probabilities. Combining
        these probabilities with the known OD demand, the model calculates the specific
        traffic flow assigned to each individual path.
    """
    def __init__(self, in_feats: int, out_feats: int, num_heads: int, pathMaxLength_SegmentLight: int):
        """
        Initializes the RouteLearningModel.

        Args:
            in_feats (int): The input feature dimensionality for the GAT layer (typically path embedding size).
            out_feats (int): The output feature dimensionality per head for the GAT layer.
            num_heads (int): The number of attention heads in the GAT layer.
            pathMaxLength_SegmentLight (int): The maximum length of a path when including both segments and lights,
                                              used for reshaping GAT outputs.
        """
        super(RouteLearningModel, self).__init__()
        self.num_heads = num_heads
        self.out_feats = out_feats
        self.pathMaxLength_SegmentLight = pathMaxLength_SegmentLight

        self.gatconv = dglnn.GATConv(in_feats=in_feats,
                                     out_feats=out_feats,
                                     num_heads=num_heads,
                                     allow_zero_in_degree=True)

        self.linear = nn.Sequential(
            nn.Linear(out_feats * num_heads * pathMaxLength_SegmentLight, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

        self.linear_trans = nn.Linear(in_features=out_feats * num_heads * pathMaxLength_SegmentLight,
                                      out_features=1,
                                      bias=False)

        self.od2PathNumModel = od2PathNumModel()

    def forward(self, graph):
        # Extract the subgraph representing relationships between 'od' and 'path' nodes.
        # This subgraph is crucial for focusing on the path selection process.
        g_sub = dgl.metapath_reachable_graph(graph, ['select-', 'select+'])
        
        # Retrieve the pre-computed node embeddings (segmentLight) from the subgraph.
        routeLearningEmbed = g_sub.ndata['embedding_segmentLight'].to(torch.float32)

        # --- Stage 1: Learn Path Selection Scores (Logits) using GAT ---
        # Add self-loops to the subgraph to enable self-attention for GAT.
        g_sub = dgl.add_self_loop(g_sub)
        # Apply the Graph Attention Network (GAT) layer to learn context-aware embeddings.
        gatEmb = self.gatconv(g_sub, routeLearningEmbed)
        
        # Flatten the GAT output and pass it through a sequence of linear layers
        # to derive a scalar path score (logit).
        gatEmb = gatEmb.view(-1, self.out_feats * self.num_heads * self.pathMaxLength_SegmentLight)
        gatEmb_nor = self.linear(gatEmb) # One path for non-linear transformation.
        wx = self.linear_trans(gatEmb) # Another path for direct linear transformation.
        
        # Store the learned path scores (logits) back into the 'path' nodes of the original graph.
        # This combined score will be used as input for subsequent probability calculation.
        graph.nodes['path'].data['gatEmb'] = gatEmb_nor + wx

        # --- Stage 2: Traffic Assignment based on OD Demand and Path Scores ---
        # Extract a bipartite subgraph containing only 'select-' and 'select+' relationships
        # for the traffic assignment mechanism.
        g_select = graph.edge_type_subgraph(['select-', 'select+'])
        
        # Invoke the `od2PathNumModel` to compute traffic flow for each path
        # by converting path scores to probabilities and distributing OD demand.
        predFlow, selectProb = self.od2PathNumModel(g_select, get_selectPro=True)

        return predFlow, selectProb
