import sys
import time
import os
from datetime import datetime

import torch
from dgl import load_graphs
from torch.utils.data import DataLoader
from tqdm import tqdm

# Import the custom modules: dataset classes, batch functions, models, utility functions
from traffnet.data.pretrain_dataset import PreTrainRouteLearningDataset, collect_fn_preSelPath
from traffnet.models.pretrainable_route_choice_model import PretrainRouteLearningModel
from traffnet.utils.general_utils import getPathMaxSize

from traffnet.data.dataset import DataSetSumoSy, traffNet_collect_fn
from traffnet.models.traffic_prediction_model import PredTraffModel_sumosy


# Get the current time and format as a string
current_time = datetime.now().strftime('%Y%m%d_%H%M%S')  # Format as "YYYYMMDD_HHMMSS"

HeteroGraph_NoFeatures_filePath = '1_DataForCreateTripGraphs/4_HeteroGraphSeq_WithFeatures/4_HeteroGraph_WithFeatures_0.bin'
ODPath_mapping_filePath = '0_DataSets-TraffnetTSC-s/5_traffic_odPath_mapping.csv'
HeteroGraph_WithFeatures_filePath = '1_DataForCreateTripGraphs/4_HeteroGraphSeq_WithFeatures/4_HeteroGraph_WithFeatures_{}.bin'
pathSelParams_filePath = f'2_PretrainRLModel_results/pretrainRLModel_{current_time}/'
# TrainTraffNet_results_filePath = f'3_TrainTestModel_results/traffNet_{current_time}/'

# Set model training related parameters
window_width = 9  # Window width of the input sequence
out_len = 1  # Output length of the model, 1 means each input sequence corresponds to one prediction value
batch_size = 16  # Training sample size per batch
epochs = 10  # Number of training epochs, set to 10

# Set training, validation and test timestamps, unit is hours
timestampsTrain = 30 * 1  # Timestamps for training set
timestampsVal = 30 * 1  # Timestamps for validation set
# timestampsTest = 3 * 30  # Timestamps for test set

# Set start indices for training, validation and test sets
train_start_idx = 0
val_start_idx = train_start_idx + timestampsTrain
# test_start_idx = val_start_idx + timestampsVal

# Load heterogeneous graph with no features to get graph template
try:
    graph_template = load_graphs(HeteroGraph_NoFeatures_filePath, [0])[0][0]
except Exception as e:
    print(f"Failed to load graph: {e}")
    graph_template = None

if graph_template is not None:
    # Get the number of segment nodes in the graph
    num_segments = graph_template.num_nodes('segment')
    num_lights = graph_template.num_nodes('light')
    num_paths = graph_template.num_nodes('path')

    # Model parameters
    segmentLightIDEmbedding_dim = graph_template.nodes['path'].data['segmentLightId'].shape[-1]
    pathSegmentLightFeat_dim = graph_template.nodes['path'].data['pathSegmentLightFeat'].shape[-1]

# Get the maximum sequence length of the path node dictionary
try:
    pathMaxLength_Segment, pathMaxLength_SegmentLight = getPathMaxSize(
        pathNodeDictFileName="0_DataSets-TraffnetTSC-s/5_traffic_odPath_mapping.csv")
except Exception as e:
    print(f"Failed to get path max size: {e}")
    pathMaxLength_Segment, pathMaxLength_SegmentLight = 0, 0

# Check if GPU is available, use GPU if so, otherwise use CPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

if graph_template is not None:
    # Initialize the model, and place it on the appropriate device (GPU or CPU)
    model = PretrainRouteLearningModel(
        pathMaxLength=pathMaxLength_SegmentLight,
        num_segments=num_segments + num_lights
    ).to(device)
    print(model)

    # Define loss function and optimizer
    criterion = torch.nn.MSELoss()  # Mean squared error loss function
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)  # Adam optimizer, learning rate 0.0001

    try:
        # Create training set
        train_dataset = PreTrainRouteLearningDataset(
            datasetType='Train',  # Dataset type: training set
            timestamps=timestampsTrain,
            window_width=window_width,
            out_len=out_len,
            start_idx=train_start_idx,
            HeteroGraph_WithFeatures_filePath=HeteroGraph_WithFeatures_filePath)
        print('trainDataset is ok....')

        # Create training dataloader, using custom batch processing function
        train_dataloader = DataLoader(
            dataset=train_dataset,
            batch_size=batch_size,  # Data size per batch
            shuffle=True,  # Whether to randomly shuffle data
            collate_fn=collect_fn_preSelPath)
        print('trainDataLoader is ok....')

        # Create validation set
        val_dataset = PreTrainRouteLearningDataset(
            datasetType='Val',  # Dataset type: validation set
            timestamps=timestampsVal,
            window_width=window_width,
            out_len=out_len,
            start_idx=val_start_idx,
            HeteroGraph_WithFeatures_filePath=HeteroGraph_WithFeatures_filePath)
        print('valDataset is ok....')

        # Create validation dataloader
        val_dataloader = DataLoader(
            dataset=val_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collect_fn_preSelPath)
        print('valDataLoader is ok....')

        # Initialize start epoch for training
        start_epoch = 0
        min_val_total_loss = 100000000  # Set an exceptionally large initial minimum validation loss to save the best model

        # Train the model
        for epoch in range(epochs):  # Iterate through all training epochs
            epoch_start_time = time.time()  # Record start time for the current epoch
            train_loader_tqdm = tqdm(train_dataloader, desc="Processing", colour="white")
            val_loader_tqdm = tqdm(val_dataloader, desc="Processing", colour="white")

            # Training phase
            train_total_loss = 0  # Initialize total training set loss
            model.train()  # Set model to training mode
            for i, data in enumerate(train_loader_tqdm):  # Iterate through training dataloader
                torch.cuda.empty_cache()  # Clear GPU cache
                optimizer.zero_grad()  # Clear optimizer gradients

                # Migrate data to appropriate device (GPU or CPU)
                batchGraphSeq = data[0].to(device)
                labels = data[1].reshape(-1, 1).to(torch.float32).to(device)  # Convert labels to float32 and migrate

                # Model forward pass
                logits, _ = model(batchGraphSeq)

                # Calculate loss
                loss = criterion(logits, labels)
                train_total_loss += loss.item()  # Accumulate loss
                loss.backward()  # Backpropagation to compute gradients
                optimizer.step()  # Update model parameters

                train_loader_tqdm.set_postfix({'loss': loss.item()})

            # Calculate average training loss
            train_loss = train_total_loss / len(train_dataloader)

            # Validation phase
            model.eval()  # Set model to evaluation mode
            val_total_loss = 0  # Initialize total validation set loss

            with torch.no_grad():  # Do not compute gradients during validation
                for val_data in val_loader_tqdm:  # Iterate through validation dataloader
                    batchGraphSeq = val_data[0].to(device)
                    labels = val_data[1].reshape(-1, 1).to(torch.float32).to(device)

                    # Model forward pass
                    logits, _ = model(batchGraphSeq)

                    # Calculate loss
                    loss = criterion(logits, labels)
                    val_total_loss += loss.item()  # Accumulate loss

                    val_loader_tqdm.set_postfix({'loss': loss.item()})

            # Calculate average validation loss
            val_loss = val_total_loss / len(val_dataloader)
            epoch_end_time = time.time()  # Record end time for the current epoch

            # If the save path does not exist, create it
            if not os.path.exists(pathSelParams_filePath):
                os.makedirs(pathSelParams_filePath)

            # Write training and validation loss, as well as time elapsed, into a file
            with open(f'{pathSelParams_filePath}loss_sumosy.txt', 'a') as f:
                f.write(f"[epoch:{(epoch + start_epoch)} | train_total_loss:{train_total_loss},val_total_loss:{val_total_loss} "
                        f"| avgbatchTrainLoss:{train_loss},avgbatchValLoss:{val_loss} | time:{epoch_end_time - epoch_start_time}\n")

            # Output loss and time info for the current epoch
            print(f"[epoch:{epoch + start_epoch} | train_total_loss:{train_total_loss},val_total_loss:{val_total_loss} "
                  f"| avgbatchTrainLoss:{train_loss},avgbatchValLoss:{val_loss} | time:{epoch_end_time - epoch_start_time}")

            # If current validation loss is less than the historical minimum, save the current model
            if min_val_total_loss > val_total_loss:
                # Save model parameters
                torch.save(model, f'{pathSelParams_filePath}pathSel.pkl')
                # Save state_dict
                torch.save(model.state_dict(), f'{pathSelParams_filePath}pathSel.pth')
                min_val_total_loss = val_total_loss  # Update minimum validation loss
    except Exception as e:
        print(f"Skipping pretrain dataset due to missing paths or files: {e}")

print("\n--- Starting PredTraffModel_sumosy phase ---\n")

# Get current time and format as string
current_time = datetime.now().strftime('%Y%m%d_%H%M%S')

HeteroGraph_NoFeatures_filePath = '1_DataForCreateTripGraphs/2_HeteroGraph_NoFeatures/2_HeteroGraph_NoFeatures.bin'
ODPath_mapping_filePath = '0_DataSets-TraffnetTSC-s/5_traffic_odPath_mapping.csv'
HeteroGraph_WithFeatures_filePath = '1_DataForCreateTripGraphs/5_BatchHeteroGraphSeq_WithFeatures/5_BatchHeteroGraph_WithFeatures_{}.bin'
BatchSegmentFlow_filePath = '1_DataForCreateTripGraphs/5_BatchSegmentFlow/5_BatchSegmentFlow.npz'
TrainTraffNet_results_filePath = f'3_TrainTestModel_results/traffNet_{current_time}/'
weights_filepath = f'{pathSelParams_filePath}/pathSel.pth'

print(f"pathMaxLength_Segment: {pathMaxLength_Segment}, pathMaxLength_SegmentLight: {pathMaxLength_SegmentLight}")

window_width = 9
batch_size = 10
horizon = 7
lr = 0.00005
# epochs = 2  # Originally 10000

# Set training, validation and test timestamps, unit is s
timestampsTrain = 1 * 30  # Timestamps for training set
timestampsVal = 1 * 20 - window_width  # Timestamps for validation set
# timestampsTest = 1 * 2  # Timestamps for test set

# Start indices for training, testing, and validation sets
train_start_idx = 0
val_start_idx = train_start_idx + timestampsTrain  # 60*24*5
# test_start_idx = val_start_idx + timestampsVal  # 60*24*6

try:
    graph_template = load_graphs(HeteroGraph_NoFeatures_filePath, [0])[0][0]
    # Get the number of segment nodes and light nodes in the graph
    num_segments = graph_template.num_nodes('segment')
    num_lights = graph_template.num_nodes('light')
    num_paths = graph_template.num_nodes('path')

    # Load dataset, graph from (t:t + horizon) and vehicle flows
    train_dataset = DataSetSumoSy(
        datasetType='Train',
        timestamps=timestampsTrain,
        window_width=window_width,
        horizon=horizon,
        start_idx=train_start_idx,
        HeteroGraph_WithFeatures_filePath=HeteroGraph_WithFeatures_filePath,
        BatchSegmentFlow_filePath=BatchSegmentFlow_filePath)
    print('trainDataset is ok....')
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=traffNet_collect_fn)
    print('trainDataLoader is ok....')

    val_dataset = DataSetSumoSy(
        datasetType='Val',
        timestamps=timestampsVal,
        window_width=window_width,
        horizon=horizon,
        start_idx=val_start_idx,
        HeteroGraph_WithFeatures_filePath=HeteroGraph_WithFeatures_filePath,
        BatchSegmentFlow_filePath=BatchSegmentFlow_filePath)
    print('valDataset is ok....')
    val_dataloader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=traffNet_collect_fn)

    # Define model, objective function, optimizer
    start_epoch = 0
    model = PredTraffModel_sumosy(
        pathMaxLength_SegmentLight=pathMaxLength_SegmentLight,
        pathMaxLength_Segment=pathMaxLength_Segment,
        num_segmentLight=num_segments + num_lights,
        num_segments=num_segments,
        window_width=window_width,
        batch_size=batch_size,
        horizon=horizon)
    model.to(device)
    print(model)

    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Load pre-trained parameters
    try:
        pre_weights_dict = torch.load(weights_filepath, map_location=device)
        missing_keys, unexpected_keys = model.load_state_dict(pre_weights_dict, strict=False)
        print(f'missing_keys:{missing_keys}')
        print(f'unexpected_keys:{unexpected_keys}')
    except Exception as e:
        print(f"Pretrained weights could not be loaded: {e}")

    print(f'batch_size:{batch_size}')
    # Start training
    min_val_total_loss = 10000
    for epoch in range(epochs):
        epoch_start_time = time.time()
        # Train model......
        train_total_loss = 0
        train_loader_tqdm = tqdm(train_dataloader,  desc=f"Epoch {epoch}")

        model.train()
        for i, data in enumerate(train_loader_tqdm):
            torch.cuda.empty_cache()
            optimizer.zero_grad()

            batchGraphSeq = data[0].to(device)
            labels = data[1].to(torch.float32).to(device)
            logits, _, _ = model(batchGraphSeq)

            loss = criterion(logits, labels)

            train_total_loss = train_total_loss + loss.item()

            loss.backward()
            optimizer.step()

            train_loader_tqdm.set_postfix({'loss': loss.item()})

        train_loss = train_total_loss / len(train_dataloader)

        # Validate model....
        model.eval()

        val_total_loss = 0
        val_loader_tqdm = tqdm(val_dataloader,   desc=f"Epoch {epoch}")

        with torch.no_grad():
            for val_data in val_loader_tqdm:
                batchGraphSeq = val_data[0].to(device)
                labels = val_data[1].to(torch.float32).to(device)

                logits, _, _ = model(batchGraphSeq)

                loss = criterion(logits, labels)
                val_total_loss = val_total_loss + loss.item()

                val_loader_tqdm.set_postfix({'loss': loss.item()})

        val_loss = val_total_loss / len(val_dataloader)
        epoch_end_time = time.time()

        if not os.path.exists(TrainTraffNet_results_filePath):
            os.makedirs(TrainTraffNet_results_filePath)

        with open(f'{TrainTraffNet_results_filePath}_lossInfo_horizon_{horizon}.txt', 'a') as f:
            f.write(
                f"[epoch:{(epoch + start_epoch)} | train_total_loss:{train_total_loss},val_total_loss:{val_total_loss} | avgbatchTrainLoss:{train_loss},avgbatchValLoss:{val_loss} | time:{epoch_end_time - epoch_start_time}\n")
        print(
            f"[epoch:{epoch + start_epoch} | train_total_loss:{train_total_loss},val_total_loss:{val_total_loss} | avgbatchTrainLoss:{train_loss},avgbatchValLoss:{val_loss} | time:{epoch_end_time - epoch_start_time}")

        if min_val_total_loss > val_total_loss:
            current_time = datetime.now().strftime('%Y%m%d_%H%M%S')  # Format as "YYYYMMDD_HHMMSS"

            torch.save(model, f'{TrainTraffNet_results_filePath}epoch_{epoch}_horizon_{horizon}_{current_time}.pkl')
            min_val_total_loss = val_total_loss
except Exception as e:
    print(f"Skipping pred traff dataset training due to missing files: {e}")
