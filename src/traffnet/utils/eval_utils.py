"""
Traffic Prediction Model Evaluation Utilities

Purpose:
This script provides a collection of utility functions designed for evaluating the
performance of traffic prediction models, particularly those developed within the
SUMO simulation framework. It implements standard regression metrics such as
Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) to quantify the
accuracy of model predictions against ground truth labels.

The utilities are structured to work with PyTorch DataLoaders and models, facilitating
seamless integration into the model training and testing pipeline.
"""
import torch
import numpy as np
from tqdm import tqdm
import sys
from matplotlib import pyplot as plt # Imported but not used in current functions
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error


def evaluateTraffNet(dataloader, model, edgeNum: int, modelName: str):
    """
    Evaluates the performance of a traffic prediction model using MAE and RMSE.

    This function processes a DataLoader, makes predictions using the provided model,
    and then computes Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE)
    between the model's output and the true labels. This is designed for general
    traffic prediction where the output is expected to be segment-level flow/count.

    Args:
        dataloader (torch.utils.data.DataLoader): DataLoader providing batched input data and labels.
        model (torch.nn.Module): The prediction model to be evaluated.
        edgeNum (int): The total number of road segments (edges) in the network.
        modelName (str): A string identifier for the model being evaluated (for print output).
    """
    allLogit = []
    allLabels = []
    with torch.no_grad():
        dataloader = tqdm(dataloader, file=sys.stdout)
        for i, data in enumerate(dataloader):
            torch.cuda.empty_cache() # Clear CUDA cache to prevent memory issues.
            batchGraphSeq = data[0].to(torch.device('cuda:0'))
            labels = data[1].to(torch.float32).to(torch.device('cuda:0'))
            # Model typically returns (logits, predicted_flow, path_flow)
            logits, predFlow, pathFlow = model(batchGraphSeq)

            # Ensure predictions are non-negative.
            logits[logits<0] = 0
            allLabels.append(labels)
            allLogit.append(logits)

    # Convert collected logits and labels to NumPy arrays for metric calculation.
    allLogitNumpy = torch.vstack(allLogit).squeeze(dim=1).cpu().numpy().reshape(-1, edgeNum)
    allLabelsNumpy = torch.vstack(allLabels).squeeze(dim=1).cpu().numpy().reshape(-1, edgeNum)

    # Calculate evaluation metrics.
    mae = mean_absolute_error(allLabelsNumpy, allLogitNumpy)
    rmse = np.sqrt(mean_squared_error(allLabelsNumpy, allLogitNumpy))

    print(modelName + f":   RMSE:{rmse:.4f}, MAE:{mae:.4f}")



def evaluateTraff_sumosy(dataloader, model, edgeNum: int, modelName: str, out_len: int):
    """
    Evaluates the performance of a traffic prediction model for SUMO-specific outputs,
    typically predicting over a future horizon (`out_len`). It computes
    Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) across all timesteps
    and segments in the prediction horizon.

    Args:
        dataloader (torch.utils.data.DataLoader): DataLoader providing batched input data and labels.
        model (torch.nn.Module): The prediction model to be evaluated.
        edgeNum (int): The total number of road segments (edges) in the network.
        modelName (str): A string identifier for the model being evaluated (for print output).
        out_len (int): The length of the prediction horizon (number of future timesteps predicted).
    """
    allLogit = []
    allLabels = []
    with torch.no_grad():
        dataloader = tqdm(dataloader, file=sys.stdout)
        for i, data in enumerate(dataloader):
            # Move data to the appropriate device.
            batchGraphSeq = data[0].to(torch.device('cuda:0'))
            labels = data[1].to(torch.float32).to(torch.device('cuda:0'))
            # Model typically returns (logits, predicted_path_flow, path_flow_ground_truth)
            logits,_,_ = model(batchGraphSeq)
            # Ensure predictions are non-negative.
            logits[logits < 0] = 0
            allLabels.append(labels)
            allLogit.append(logits)

    # Convert collected logits and labels to NumPy arrays.
    # The `squeeze(dim=1)` is used to remove an unnecessary dimension if present.
    allLogitNumpy = torch.vstack(allLogit).squeeze(dim=1).cpu().numpy()
    allLabelsNumpy = torch.vstack(allLabels).squeeze(dim=1).cpu().numpy()

    # Reshape the arrays to flatten the horizon and segment dimensions for overall metric calculation.
    # The shape becomes (num_samples * horizon, edgeNum).
    allLogitNumpy = allLogitNumpy.reshape(-1, edgeNum * out_len)
    allLabelsNumpy = allLabelsNumpy.reshape(-1, edgeNum * out_len)

    # Calculate evaluation metrics.
    mae = mean_absolute_error(allLabelsNumpy, allLogitNumpy)
    rmse = np.sqrt(mean_squared_error(allLabelsNumpy, allLogitNumpy))

    print(modelName + f":   RMSE:{rmse:.4f}, MAE:{mae:.4f}")


def evaluateTraff_taxibj(dataloader, model, edgeNum: int,
                              modelName: str, device,out_len: int):
    """
    Evaluates the performance of a traffic prediction model specifically tailored
    for the TaxiBJ dataset, or similar contexts where per-horizon evaluation
    might be desired but overall metrics are primarily reported.

    This function processes a DataLoader, makes predictions using the provided model,
    and then computes Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE)
    between the model's output and the true labels, similar to `evaluateTraff_sumosy`.
    It uses a specified device for computation.

    Args:
        dataloader (torch.utils.data.DataLoader): DataLoader providing batched input data and labels.
        model (torch.nn.Module): The prediction model to be evaluated.
        edgeNum (int): The total number of road segments (edges) in the network.
        modelName (str): A string identifier for the model being evaluated (for print output).
        device (torch.device): The computing device (e.g., 'cuda' or 'cpu').
        out_len (int): The length of the prediction horizon.
    """
    allLogit = []
    allLabels = []
    with torch.no_grad():
        dataloader = tqdm(dataloader, file=sys.stdout)
        for i, data in enumerate(dataloader):
            # Move data to the specified device.
            batchGraphSeq = data[0].to(device)
            labels = data[1].to(torch.float32).to(device)
            # Model typically returns (logits, predicted_path_flow, path_flow_ground_truth)
            logits,_,_ = model(batchGraphSeq)
            # Ensure predictions are non-negative.
            logits[logits < 0] = 0
            allLabels.append(labels)
            allLogit.append(logits)


    # Convert collected logits and labels to NumPy arrays.
    allLogitNumpy = torch.vstack(allLogit).squeeze(dim=1).cpu().numpy()
    allLabelsNumpy = torch.vstack(allLabels).squeeze(dim=1).cpu().numpy()

    # Reshape the arrays to flatten the horizon and segment dimensions for overall metric calculation.
    allLogitNumpy = allLogitNumpy.reshape(-1, edgeNum * out_len)
    allLabelsNumpy = allLabelsNumpy.reshape(-1, edgeNum * out_len)

    # Calculate overall evaluation metrics.
    mae = mean_absolute_error(allLabelsNumpy, allLogitNumpy)
    rmse = np.sqrt(mean_squared_error(allLabelsNumpy, allLogitNumpy))

    print(modelName + f":   RMSE:{rmse:.4f}, MAE:{mae:.4f}")