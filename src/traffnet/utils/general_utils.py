"""
Traffic Network Utility Functions

Purpose:
This script provides a collection of utility functions designed to support various
data manipulation, feature processing, and data visualization tasks within the
traffic network modeling and simulation project. These functions are typically
used for:
-   Padding and extending feature tensors to a consistent size.
-   Extracting and structuring path-specific features.
-   Calculating maximum path lengths for model configuration.
-   Saving tensor data for visualization and debugging purposes.
"""
import pandas as pd
import torch
import numpy as np
import os
import json


def expendDyInitFeature(x: torch.Tensor, max_size: int) -> torch.Tensor:
    """
    Pads a 2D tensor `x` with zeros along its first dimension to reach `max_size`.
    If `x` is already larger than `max_size`, it will be truncated.

    Args:
        x (torch.Tensor): The input 2D tensor of shape (current_size, feature_dim).
        max_size (int): The target size for the first dimension.

    Returns:
        torch.Tensor: The padded or truncated tensor.
    """
    # Ensure padding is correctly shaped for features
    padding = torch.zeros(((max_size - x.shape[0]), x.shape[1]))
    x_new = torch.vstack((x, padding))
    return x_new

def expendDyInitFeaturePadInf(x: torch.Tensor, max_size: int) -> torch.Tensor:
    """
    Pads a 2D tensor `x` with infinity values along its first dimension to reach `max_size`.
    This is useful when padded values should not influence certain calculations (e.g., min operations).

    Args:
        x (torch.Tensor): The input 2D tensor of shape (current_size, feature_dim).
        max_size (int): The target size for the first dimension.

    Returns:
        torch.Tensor: The padded tensor with infinity values.
    """
    # Create padding tensor filled with positive infinity.
    padding = torch.ones(((max_size - x.shape[0]), x.shape[1])) * torch.tensor(float('inf'))
    x_new = torch.vstack((x, padding))
    return x_new

def getPathFeat(numpathnode: int, PathNodeDict_reverse: dict, max_size: int, segment_feats: torch.Tensor, segmentNodeDict: dict) -> torch.Tensor:
    """
    Extracts and pads segment features for a given set of paths.

    This function iterates through a dictionary of paths, extracts the features
    of the segments constituting each path, and then pads these feature sequences
    with zeros to a uniform `max_size`.

    Args:
        numpathnode (int): The total number of paths to process.
        PathNodeDict_reverse (dict): A dictionary mapping path indices to lists of segment IDs.
        max_size (int): The target maximum length for each path's feature sequence.
        segment_feats (torch.Tensor): A tensor containing features for all segments,
                                      indexed by segment ID (e.g., shape `(num_segments, feature_dim)`).
        segmentNodeDict (dict): A dictionary mapping segment IDs (strings) to their
                                integer indices in `segment_feats`.

    Returns:
        torch.Tensor: A tensor containing the padded path features,
                      with shape `(num_paths, max_size, feature_dim)`.
    """
    # Initialize a dummy tensor with a zero first row. This pattern is used to
    # efficiently stack features without repeatedly re-allocating memory,
    # and the first row is removed at the end.
    path_feat_Tensor = torch.zeros(1, max_size, segment_feats.shape[1])
    for i in range(numpathnode):
        path_t = PathNodeDict_reverse[i]
        first_line = torch.zeros(1, segment_feats.shape[1])
        for segment in path_t:
            first_line = torch.vstack((first_line, segment_feats[segmentNodeDict[segment]]))
        path_feature = first_line[1:] # Remove the dummy first row.

        # Pad the extracted path features to the `max_size`.
        expendFeature = expendDyInitFeature(path_feature, max_size)
        path_feat_Tensor = torch.vstack((path_feat_Tensor, expendFeature.unsqueeze(dim=0)))
    return path_feat_Tensor[1:] # Remove the initial dummy first row.


def getPathFeatPadWithInf(numpathnode: int, PathNodeDict_reverse: dict, max_size: int, segment_feats: torch.Tensor, segmentNodeDict: dict) -> torch.Tensor:
    """
    Extracts and pads segment features for a given set of paths, using infinity as padding value.

    This function is similar to `getPathFeat` but pads the path feature sequences with
    positive infinity to a uniform `max_size`.

    Args:
        numpathnode (int): The total number of paths to process.
        PathNodeDict_reverse (dict): A dictionary mapping path indices to lists of segment IDs.
        max_size (int): The target maximum length for each path's feature sequence.
        segment_feats (torch.Tensor): A tensor containing features for all segments.
        segmentNodeDict (dict): A dictionary mapping segment IDs to their integer indices.

    Returns:
        torch.Tensor: A tensor containing the padded path features (with infinity),
                      with shape `(num_paths, max_size, feature_dim)`.
    """
    path_feat_Tensor = torch.zeros(1, max_size, segment_feats.shape[1])
    for i in range(numpathnode):
        path_t = PathNodeDict_reverse[i]
        first_line = torch.zeros(1, segment_feats.shape[1])
        for segment in path_t:
            first_line = torch.vstack((first_line, segment_feats[segmentNodeDict[segment]]))
        path_feature = first_line[1:]

        expendFeature = expendDyInitFeaturePadInf(path_feature, max_size)
        path_feat_Tensor = torch.vstack((path_feat_Tensor, expendFeature.unsqueeze(dim=0)))
    return path_feat_Tensor[1:]


# The following `_taxibj` functions appear to be legacy or project-specific
# variants, possibly from a different dataset or context (e.g., TaxiBJ).
# Their usage in the current project context should be verified.

def getPathFeat_taxibj(numpathnode: int, PathNodeDict_reverse: dict, max_size: int, segment_feats: torch.Tensor) -> torch.Tensor:
    """
    Extracts and pads segment features for paths (TaxiBJ variant).

    This variant assumes `segment_feats` can be directly indexed by segment ID from `PathNodeDict_reverse`.

    Args:
        numpathnode (int): The total number of paths to process.
        PathNodeDict_reverse (dict): A dictionary mapping path indices to lists of segment IDs.
        max_size (int): The target maximum length for each path's feature sequence.
        segment_feats (torch.Tensor): A tensor containing features for all segments (directly indexable).

    Returns:
        torch.Tensor: A tensor containing the padded path features,
                      with shape `(num_paths, max_size, feature_dim)`.
    """
    path_feat_Tensor = torch.zeros(1, max_size, segment_feats.shape[1])
    for i in range(numpathnode):
        path_t = PathNodeDict_reverse[i]
        first_line = torch.zeros(1, segment_feats.shape[1])
        for segment in path_t:
            first_line = torch.vstack((first_line, segment_feats[segment]))
        path_feature = first_line[1:]

        expendFeature = expendDyInitFeature(path_feature, max_size)
        path_feat_Tensor = torch.vstack((path_feat_Tensor, expendFeature.unsqueeze(dim=0)))
    return path_feat_Tensor[1:]


def getPathFeatPadWithInf_taxibj(numpathnode: int, PathNodeDict_reverse: dict, max_size: int, segment_feats: torch.Tensor) -> torch.Tensor:
    """
    Extracts and pads segment features for paths using infinity (TaxiBJ variant).

    Similar to `getPathFeatPadWithInf`, but for the TaxiBJ context where `segment_feats`
    might be directly indexable by segment ID from `PathNodeDict_reverse`.

    Args:
        numpathnode (int): The total number of paths to process.
        PathNodeDict_reverse (dict): A dictionary mapping path indices to lists of segment IDs.
        max_size (int): The target maximum length for each path's feature sequence.
        segment_feats (torch.Tensor): A tensor containing features for all segments (directly indexable).

    Returns:
        torch.Tensor: A tensor containing the padded path features (with infinity),
                      with shape `(num_paths, max_size, feature_dim)`.
    """
    path_feat_Tensor = torch.zeros(1, max_size, segment_feats.shape[1])
    for i in range(numpathnode):
        path_t = PathNodeDict_reverse[i]
        first_line = torch.zeros(1, segment_feats.shape[1])
        for segment in path_t:
            first_line = torch.vstack((first_line, segment_feats[segment]))
        path_feature = first_line[1:]

        expendFeature = expendDyInitFeaturePadInf(path_feature, max_size)
        path_feat_Tensor = torch.vstack((path_feat_Tensor, expendFeature.unsqueeze(dim=0)))
    return path_feat_Tensor[1:]









def getPathMaxSize(pathNodeDictFileName: str) -> tuple[int, int]:
    """
    Determines the maximum path lengths (in terms of segments and segment-lights)
    from a CSV file containing path mapping information.

    Args:
        pathNodeDictFileName (str): The file path to the CSV containing path mapping data.
                                    Expected to have 'CompletedPathLength' and 'PathLength' columns.

    Returns:
        tuple[int, int]: A tuple containing (pathMaxLength_Segment, pathMaxLength_SegmentLight),
                         representing the maximum length for segments-only paths and
                         segment-light paths, respectively.
    """
    df = pd.read_csv(pathNodeDictFileName)

    # Find the maximum values for path lengths.
    pathMaxLength_SegmentLight = df['CompletedPathLength'].max()
    pathMaxLength_Segment = df['PathLength'].max()

    return pathMaxLength_Segment, pathMaxLength_SegmentLight


def getOd2Path_t(t: int, total_path_count_t: dict, allOd_dict: dict, allPath_dict: dict) -> np.ndarray:
    """
    Generates an array mapping OD pairs to paths for a specific timestep.

    Args:
        t (int): The current timestep.
        total_path_count_t (dict): A dictionary where keys are timesteps and values
                                   are dictionaries of paths and their counts for that timestep.
        allOd_dict (dict): A dictionary mapping OD pairs (tuples) to their integer IDs.
        allPath_dict (dict): A dictionary mapping paths (tuples of segments) to their integer IDs.

    Returns:
        np.ndarray: A NumPy array where each row represents an (OD_ID, Path_ID) pair
                    active at the given timestep `t`.
    """
    od2path = []
    # Get all paths active at timestep `t`.
    paths_at_t = list(total_path_count_t[t].keys())
    for path in paths_at_t:
        # Determine the Origin-Destination pair for the current path.
        od = (path[0], path[-1])
        # Append the integer IDs of the OD pair and the path.
        od2path.append([allOd_dict[od], allPath_dict[path]])
    od2path_array = np.array(od2path)
    return od2path_array


def save_tensor_to_json(tensor: torch.Tensor, file_name: str):
    """
    Saves the first 10 data samples (or fewer if the tensor has less than 10)
    from the first dimension of a PyTorch Tensor to a JSON file.
    The JSON file is stored in a 'data_visualization' folder, created one level
    above the current script's directory.

    Args:
        tensor (torch.Tensor): The input Tensor data (supports arbitrary dimensions).
        file_name (str): The base name for the JSON file ('.json' extension will be added automatically).
    """
    # Check if the input is a PyTorch Tensor.
    if not isinstance(tensor, torch.Tensor):
        raise ValueError("Input data must be a PyTorch Tensor!")

    # Add '.json' extension if not already present.
    if not file_name.endswith(".json"):
        file_name += ".json"

    # Extract the first `num_samples` (max 10) from the first dimension.
    num_samples = min(10, tensor.shape[0])
    tensor_data = tensor[:num_samples].tolist()  # Convert to standard Python list for JSON serialization.

    # Construct the JSON data structure.
    tensor_json = {
        "shape": [num_samples] + list(tensor.shape[1:]),  # Shape reflecting the extracted data.
        "data": tensor_data  # The extracted tensor data.
    }

    # Determine the save path: 'data_visualization' folder one level up.
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
    save_dir = os.path.join(parent_dir, "data_visualization")

    # Create the 'data_visualization' folder if it does not exist.
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Construct the full save path.
    save_path = os.path.join(save_dir, file_name)

    # Save the data to a JSON file.
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(tensor_json, f, ensure_ascii=False, indent=4)

    print(f"First {num_samples} samples of the tensor successfully saved to: {save_path}")


# =======================================================================================
# RL Utility Functions (from twm_actor_critic context)
# =======================================================================================

class AdamOptim:
    """A wrapper for the Adam optimizer that includes gradient clipping."""
    def __init__(self, params, lr, eps=1e-5, weight_decay=0, grad_clip=0):
        self.grad_clip = grad_clip
        self.optimizer = torch.optim.Adam(params, lr=lr, eps=eps, weight_decay=weight_decay)

    def step(self, loss):
        """Performs a single optimization step."""
        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.optimizer.param_groups[0]['params'], self.grad_clip)
        self.optimizer.step()

def check_no_grad(*tensors):
    """Asserts that all input tensors do not require gradients."""
    for t in tensors:
        if t is not None:
            assert not t.requires_grad
    return True

def same_batch_shape(tensors):
    """Asserts that all input tensors share the same batch shape (first two dims)."""
    if not tensors:
        return True
    shape = tensors[0].shape[:2]
    for t in tensors[1:]:
        if t is not None:
            assert t.shape[:2] == shape
    return True

def same_batch_shape_time_offset(a, b, offset):
    """
    Asserts that tensor 'a' and 'b' have the same batch shape, but 'a' has a time
    dimension that is larger by 'offset'.
    """
    assert a.shape[0] == b.shape[0]
    assert a.shape[1] == b.shape[1] + offset
    return True

def combine_metrics(metrics_list):
    """Combines a list of metric dictionaries into a single dictionary."""
    combined = {}
    for m in metrics_list:
        combined.update(m)
    return combined


