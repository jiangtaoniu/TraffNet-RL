#   grrgGrgrrggG
#   grrgGrgrrgGr
#   grrgGrgrrggG


import pandas as pd
import os

# Define file paths
segment_file_path = "5_traffic_pathSegment_mapping.csv"  # File to process
light_connections_path = "4_traffic_light_connections.csv"  # Traffic light mapping file

# Read data
try:
    segment_df = pd.read_csv(segment_file_path)
    light_connections_df = pd.read_csv(light_connections_path)
except Exception as e:
    print(f"Failed to read file: {e}")
    exit(1)

# Create Light to LightID mapping
light_to_id = dict(zip(light_connections_df['Light'], light_connections_df['LightID']))

# Create segment to segment ID mapping
segment_to_id = {}
for _, row in segment_df.iterrows():
    segment = row['Segment']
    segment_id = row['SegmentID']
    if segment not in segment_to_id:
        segment_to_id[segment] = segment_id

# Store processed paths to avoid reprocessing the same path
processed_paths = {}

# Store new data
new_rows = []

for _, row in segment_df.iterrows():
    path_id = row['PathID']
    path = row['Path']
    complete_path = row['CompletePath']

    # If the path has already been processed, skip
    if path_id in processed_paths:
        continue

    # Mark as processed
    processed_paths[path_id] = True

    # Process CompletePath, split into individual elements
    elements = complete_path.split()

    # Iterate through each element, reconstruct the table
    order_info = 0
    for element in elements:
        if len(element) == 4:  # If it's a segment
            segment_id = segment_to_id.get(element, -1)  # Look up segment ID from mapping
            new_rows.append({
                'PathID': path_id,
                'SegmentID': segment_id,
                'LightID': -1,
                'OrderInfo': order_info,
                'ElementType': 'Segment',
                'CompletePath': complete_path,
                'Segment': element,
                'Light': -1,
                'Path': path
            })
        elif len(element) == 2:  # If it's a traffic light
            # Look up traffic light ID
            light_id = light_to_id.get(element)
            if light_id is None:  # If LightID cannot be found, output warning message
                print(f"Warning: Traffic light '{element}' not found in 4_traffic_light_connections.csv to match LightID")
                light_id = -1  # Set to default value

            new_rows.append({
                'PathID': path_id,
                'SegmentID': -1,  # Segment ID should be -1
                'LightID': light_id,
                'OrderInfo': order_info,
                'ElementType': 'Light',
                'CompletePath': complete_path,
                'Segment': -1,  # Segment should be -1
                'Light': element,
                'Path': path
            })
        else:
            print(f"Unknown element type: {element}")
            continue

        # Update OrderInfo
        order_info += 1

# Create a new DataFrame
new_segment_df = pd.DataFrame(new_rows)

# Adjust column order
column_order = ['PathID', 'SegmentID', 'LightID', 'OrderInfo', 'ElementType', 'CompletePath', 'Segment', 'Light', 'Path']
new_segment_df = new_segment_df[column_order]

# Save results
output_file_path = "5_traffic_pathSegment_mapping_processed.csv"
try:
    new_segment_df.to_csv(output_file_path, index=False)
    print(f"File processing complete and saved to {output_file_path}")
except Exception as e:
    print(f"Failed to save file: {e}")
