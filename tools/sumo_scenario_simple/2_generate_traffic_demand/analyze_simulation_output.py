"""
SUMO Simulation Data Extraction Script

Core Purpose:
This script functions as a comprehensive data acquisition module for SUMO traffic simulations.
It leverages the TraCI (Traffic Control Interface) API to systematically collect a diverse
set of traffic-related metrics at each simulation timestep. The acquired dynamic and static
data are then meticulously processed and stored in multiple structured CSV files, forming
a foundational dataset suitable for subsequent analysis, model training, and research.

Workflow:
1.  **Configuration & Initialization:** Define essential file paths for network and route inputs,
    and establish output directories for all generated CSV data.
2.  **Simulation Environment Setup:** Construct a SUMO configuration file and initiate the
    simulation via the TraCI API, allowing for programmatic interaction.
3.  **Dynamic Data Extraction (Per Timestep):**
    -   Capture segment-level performance indicators: vehicle flow (count), average speed,
        and cumulative waiting time.
    -   Record Origin-Destination (OD) pair traffic volumes.
    -   Quantify path-level vehicle flow, representing traffic along specific sequences of edges.
    -   Collect real-time information to map active OD pairs to their utilized paths.
4.  **Static Relationship Generation:**
    -   Derive and store fixed mappings for OD-to-Path and Path-to-Segment relationships.
    -   Extract and document static segment properties (number of lanes, speed limits, length).
    -   Compute and record segment adjacency matrices.
    -   Extract comprehensive traffic light configurations and their associated incoming segments.
5.  **Data Post-processing and Validation:** Following simulation completion, all generated CSV
    files are sorted for data consistency and ease of analysis. Additionally, duplicate entries
    within the static segment information file are identified and removed.
"""
import math
import pandas as pd
import traci
import csv
import xml.etree.ElementTree as ET

# --- 1. Configuration ---
# Define paths for input files and output data directories
NET_FILE = "0_TraffNet-RL-Completed.net.xml"
TRIPS_FILE = "2_iterations_Path_Output\\009\\1_od_map.odtrips_009.rou.xml"
CONFIG_FILE = "4_simulation.sumocfg"

# Define paths for all output CSV files, ensuring consistent naming conventions.
TRAFFIC_FILE_PATH = "4_traffic_carNumSegment_data.csv"
OD_FILE_PATH = "4_traffic_odNum_data.csv"
ROUTE_FILE_PATH = "4_traffic_carNumPath_data.csv"
ADJACENCY_FILE_PATH = "4_traffic_segmentAdjacency_data.csv"
OD_PATH_INFO_FILE_PATH = "4_traffic_odPathCount_data.csv"
OD_PATH_MAPPING_FILE_PATH = "4_traffic_odPath_mapping.csv"
PATH_SEGMENT_MAPPING_FILE_PATH = "4_traffic_pathSegment_mapping.csv"
SEGMENT_INFO_FILE_PATH = "4_traffic_segmentInfo_data.csv"
TRAFFIC_LIGHT_STATES_FILE = "4_traffic_light_states.csv"
TRAFFIC_LIGHT_CONNECTIONS_FILE = "4_traffic_light_connections.csv"

# --- 2. Simulation Setup ---
# Dynamically create the SUMO configuration file required for this simulation run.
with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
    f.write(f"""
<configuration>
    <input>
        <net-file value="{NET_FILE}"/>
        <route-files value="{TRIPS_FILE}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="7200"/>
    </time>
</configuration>
""")

# Start the SUMO simulation using the TraCI interface.
# The `sumoBinary` can be configured to "sumo-gui" for visual debugging or "sumo" for headless execution.
sumoBinary = "sumo"
traci.start([sumoBinary, "-c", CONFIG_FILE])

# --- 3. CSV File and Writer Initialization ---
# Initialize and open all designated CSV files for data writing in append mode.
traffic_file = open(TRAFFIC_FILE_PATH, mode='w', newline='', encoding='utf-8')
od_file = open(OD_FILE_PATH, mode='w', newline='', encoding='utf-8')
route_file = open(ROUTE_FILE_PATH, mode='w', newline='', encoding='utf-8')
adjacency_file = open(ADJACENCY_FILE_PATH, mode='w', newline='', encoding='utf-8')
od_path_info_file = open(OD_PATH_INFO_FILE_PATH, mode='w', newline='', encoding='utf-8')
od_path_mapping_file = open(OD_PATH_MAPPING_FILE_PATH, mode='w', newline='', encoding='utf-8')
path_segment_mapping_file = open(PATH_SEGMENT_MAPPING_FILE_PATH, mode='w', newline='', encoding='utf-8')
segment_info_file = open(SEGMENT_INFO_FILE_PATH, mode='w', newline='', encoding='utf-8')

# Initialize CSV writers for each file and write their respective headers.
traffic_writer = csv.writer(traffic_file)
traffic_writer.writerow(["Time(s)", "SegmentID", "Segment", "SegmentFlow", "AverageSpeed", "AverageWaitingTime"])

od_writer = csv.writer(od_file)
od_writer.writerow(["Time(s)", "ODID", "OD", "ODFlow"])

route_writer = csv.writer(route_file)
route_writer.writerow(["Time(s)", "PathID", "Path", "PathFlow"])

adjacency_writer = csv.writer(adjacency_file)
adjacency_writer.writerow(["FromSegment", "ToSegment", "FromSegmentID", "ToSegmentID"])

od_path_writer = csv.writer(od_path_info_file)
od_path_writer.writerow(["Time(s)", "ODID", "PathID", "OD", "ODCount", "Path", "PathFlow"])

od_path_mapping_writer = csv.writer(od_path_mapping_file)
od_path_mapping_writer.writerow(["ODID", "PathID", "OD", "Path", "PathLength"])

path_segment_mapping_writer = csv.writer(path_segment_mapping_file)
path_segment_mapping_writer.writerow(["PathID", "SegmentID", "OrderInfo", "Path", "Segment"])

segment_info_writer = csv.writer(segment_info_file)
segment_info_writer.writerow(["SegmentID", "Segment", "SegmentLanes", "SegmentSpeed", "SegmentLength"])

# --- 4. Global State and ID Management ---
# Dictionaries to map string identifiers (e.g., edge IDs) to unique integer IDs for
# efficient data storage and machine learning model compatibility.
segment_id_map = {}
od_id_map = {}
path_id_map = {}
traffic_light_id_map = {}
direction_id_map = {"North": 0, "East": 1, "South": 2, "West": 3}

# Counters for sequentially generating new integer IDs.
segment_counter = 0
od_counter = 0
path_counter = 0
traffic_light_counter = 0

# Global dictionary to track assigned cardinal directions for traffic light connections
# to ensure unique assignment per traffic light during the extraction process.
_light_directions = {}

# --- 5. Data Extraction and Recording Functions ---

def record_traffic_flow(step, writer):
    """
    Records dynamic traffic flow metrics, including vehicle count, average speed,
    and cumulative waiting time, for each active road segment at the given simulation step.
    """
    global segment_counter
    for edge_id in traci.edge.getIDList():
        if not edge_id.startswith(":"):  # Exclude internal junction edges from consideration.
            if edge_id not in segment_id_map:
                segment_id_map[edge_id] = segment_counter
                segment_counter += 1
            segment_id = segment_id_map[edge_id]

            vehicle_count = traci.edge.getLastStepVehicleNumber(edge_id)
            if vehicle_count > 0:
                average_speed = traci.edge.getLastStepMeanSpeed(edge_id)
                vehicle_ids = traci.edge.getLastStepVehicleIDs(edge_id)
                total_waiting_time = sum(traci.vehicle.getAccumulatedWaitingTime(vid) for vid in vehicle_ids)
                average_waiting_time = total_waiting_time / vehicle_count
            else:
                average_speed = 0
                average_waiting_time = 0

            writer.writerow([step, segment_id, edge_id, vehicle_count, average_speed, average_waiting_time])

def record_od_count(step, writer):
    """
    Records the instantaneous vehicle count for each Origin-Destination (OD) pair
    active during the current simulation step.
    """
    global od_counter
    od_count = {}
    for vehicle_id in traci.vehicle.getIDList():
        route_edges = traci.vehicle.getRoute(vehicle_id)
        if len(route_edges) >= 2: # Ensure a valid route with distinct origin and destination.
            origin = route_edges[0]
            destination = route_edges[-1]
            od_pair = f"{origin}-{destination}"

            if od_pair not in od_id_map:
                od_id_map[od_pair] = od_counter
                od_counter += 1
            od_id = od_id_map[od_pair]

            od_count.setdefault(od_pair, 0)
            od_count[od_pair] += 1

    for od_pair, count in od_count.items():
        od_id = od_id_map[od_pair]
        writer.writerow([step, od_id, od_pair, count])
    return od_count

def record_route_vehicle_count(step, writer):
    """
    Records the number of vehicles currently traversing each unique path (sequence of edges)
    within the simulation.
    """
    global path_counter
    route_count = {}
    for vehicle_id in traci.vehicle.getIDList():
        route_edges = traci.vehicle.getRoute(vehicle_id)
        route = ' '.join(route_edges)

        if route not in path_id_map:
            path_id_map[route] = path_counter
            path_counter += 1
        path_id = path_id_map[route]

        route_count.setdefault(route, 0)
        route_count[route] += 1

    for route, count in route_count.items():
        path_id = path_id_map[route]
        writer.writerow([step, path_id, route, count])
    return route_count

def record_od_path_info(od_count, route_count, step):
    """
    Records the intricate relationships between Origin-Destination (OD) pairs and the
    specific paths that vehicles are currently utilizing to fulfill those OD demands.
    """
    od_path_seen = {}
    for od_pair, count in od_count.items():
        od_id = od_id_map[od_pair]
        od_path_seen.setdefault(od_id, set())

        for route, path_count in route_count.items():
            path_id = path_id_map[route]
            path_edges = route.split()
            # Verify that the path logically corresponds to the OD pair's origin and destination.
            if od_pair == f"{path_edges[0]}-{path_edges[-1]}":
                if route not in od_path_seen[od_id]:
                    od_path_writer.writerow([step, od_id, path_id, od_pair, count, route, path_count])
                    od_path_seen[od_id].add(route)

def generate_od_path_mapping():
    """
    Generates a static, comprehensive mapping of all identified Origin-Destination (OD) pairs
    to their constituent unique paths, along with the length of each path.
    """
    od_path_data = []
    for od_pair, od_id in od_id_map.items():
        for route, path_id in path_id_map.items():
            path_edges = route.split()
            if od_pair == f"{path_edges[0]}-{path_edges[-1]}":
                path_length = len(path_edges)
                od_path_data.append((od_id, path_id, od_pair, route, path_length))

    od_path_data.sort(key=lambda x: (x[0], x[1]))
    for row in od_path_data:
        od_path_mapping_writer.writerow(row)

def generate_path_segment_mapping():
    """
    Generates a static, ordered mapping of each unique path to the individual road segments
    (edges) that comprise it, including their sequential order within the path.
    """
    path_segment_data = []
    for route, path_id in path_id_map.items():
        path_edges = route.split()
        for position, segment in enumerate(path_edges):
            if segment not in segment_id_map:
                global segment_counter
                segment_id_map[segment] = segment_counter
                segment_counter += 1
            segment_id = segment_id_map[segment]
            path_segment_data.append((path_id, segment_id, position, route, segment))

    path_segment_data.sort(key=lambda x: (x[0], x[2]))
    for row in path_segment_data:
        path_segment_mapping_writer.writerow(row)

def build_adjacency_map(net_file):
    """
    Parses the SUMO network XML file (`.net.xml`) to construct a detailed adjacency map,
    identifying direct connections between all road segments.
    """
    adjacency_map = {}
    tree = ET.parse(net_file)
    root = tree.getroot()
    for edge in root.findall("edge"):
        edge_id = edge.get("id")
        to_node = edge.get("to")
        if edge_id not in adjacency_map:
            adjacency_map[edge_id] = set()
        # Identify successor edges that originate from the current edge's destination node.
        for successor_edge in root.findall(f"edge[@from='{to_node}']"):
            adjacency_map[edge_id].add(successor_edge.get("id"))
    return adjacency_map

def record_adjacency(writer):
    """
    Records the derived segment adjacency information to a CSV file, providing
    a graph representation of the road network connectivity.
    """
    adjacency_map = build_adjacency_map(NET_FILE)
    global segment_counter
    for edge_a, neighbors in adjacency_map.items():
        if edge_a not in segment_id_map:
            segment_id_map[edge_a] = segment_counter
            segment_counter += 1
        edge_a_id = segment_id_map[edge_a]

        for edge_b in neighbors:
            if not edge_a.startswith(":") and not edge_b.startswith(":"): # Exclude internal junction edges.
                if edge_b not in segment_id_map:
                    segment_id_map[edge_b] = segment_counter
                    segment_counter += 1
                edge_b_id = segment_id_map[edge_b]
                writer.writerow([edge_a, edge_b, edge_a_id, edge_b_id])

def record_segment_info(writer, edge_data):
    """
    Records static properties for each road segment (edge), including the number of
    lanes, the speed limit, and the physical length.
    Note: This function captures static data. Calling it repeatedly within the main
    simulation loop is redundant and can be optimized by calling it only once
    after all segments have been identified.
    """
    global segment_counter
    for edge_id in traci.edge.getIDList():
        if not edge_id.startswith(":"): # Exclude internal junction edges.
            if edge_id not in segment_id_map:
                segment_id_map[edge_id] = segment_counter
                segment_counter += 1
            segment_id = segment_id_map[edge_id]

            lanes = traci.edge.getLaneNumber(edge_id)
            speed = edge_data.get(edge_id, {}).get("speed", 0)
            length = edge_data.get(edge_id, {}).get("length", 0)
            writer.writerow([segment_id, edge_id, lanes, speed, length])

def load_edge_data_from_net_file(net_file):
    """
    Parses the SUMO network file to extract static speed and length attributes
    for all edges, which are not directly available via TraCI for static properties.
    """
    edge_data = {}
    tree = ET.parse(net_file)
    root = tree.getroot()
    for edge in root.findall("edge"):
        edge_id = edge.get("id")
        lanes = edge.findall("lane")
        if edge_id and lanes:
            speed = float(lanes[0].get("speed", 0))
            length = float(lanes[0].get("length", 0))
            edge_data[edge_id] = {"speed": speed, "length": length}
    return edge_data

def record_traffic_light_states(output_file, simulation_steps):
    """
    (Placeholder/Optimization Note): This function is intended to record the state of
    each traffic light at every simulation step. The current implementation is a placeholder
    and re-running the simulation or not collecting this data in the main loop is inefficient.
    For production, this logic should be fully integrated into the primary simulation loop
    to capture states in real-time, or a robust mechanism for post-simulation state retrieval
    or logging should be implemented. Data is currently not written by this function.
    """
    global traffic_light_id_map, traffic_light_counter
    print("\nRecording traffic light states (this functionality is a placeholder)...")
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Time(s)", "Light", "LightID", "LightState"])
        # The actual logic to record states per step would go here, ideally integrated
        # into the main simulation loop for efficiency.
        pass
    print(f"Traffic light state recording is placeholder. Data not written to {output_file}")


def calculate_position(tl_numeric_id, signal_x, signal_y, edge_x, edge_y):
    """
    Assigns a unique cardinal direction (North, East, South, West) to an incoming edge
    relative to a traffic light junction. This ensures that for a given traffic light,
    each connected incoming edge is associated with a distinct directional label based on
    its geometric position relative to the traffic light's center.
    """
    global _light_directions # Tracks assigned directions for each traffic light to ensure uniqueness.
    _light_directions.setdefault(tl_numeric_id, set())
    used_directions = _light_directions[tl_numeric_id]

    dx = edge_x - signal_x
    dy = edge_y - signal_y
    angle = math.degrees(math.atan2(dy, dx)) % 360

    base_directions = [("East", 0), ("North", 90), ("West", 180), ("South", 270)]
    
    direction_diffs = []
    for name, base_angle in base_directions:
        diff = abs(angle - base_angle)
        diff = min(diff, 360 - diff)
        direction_diffs.append((diff, name))

    sorted_directions = sorted(direction_diffs, key=lambda x: x[0])

    selected_direction = None
    for _, name in sorted_directions:
        if name not in used_directions:
            selected_direction = name
            used_directions.add(name)
            break
    
    if selected_direction is None:
        # Fallback: if all ideal directions are used, assign the closest available,
        # though this scenario should ideally be handled by network design.
        selected_direction = sorted_directions[0][1]
    
    return selected_direction


def extract_traffic_light_connections_with_position(net_file, output_file):
    """
    Extracts and documents the topological connections between traffic lights and
    their incoming road segments, assigning a relative cardinal direction to each
    segment based on its spatial relationship to the traffic light.
    """
    global segment_id_map, traffic_light_id_map, segment_counter, traffic_light_counter
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Light", "LightID", "Segment", "SegmentID", "Direction", "DirectionID"])

        tree = ET.parse(net_file)
        root = tree.getroot()

        for junction in root.findall("junction"):
            tl_id = junction.get("id")
            if junction.get("type") == "traffic_light":
                if tl_id not in traffic_light_id_map:
                    traffic_light_id_map[tl_id] = traffic_light_counter
                    traffic_light_counter += 1
                tl_numeric_id = traffic_light_id_map[tl_id]
                
                try:
                    signal_x, signal_y = float(junction.get("x")), float(junction.get("y"))
                except (ValueError, TypeError):
                    print(f"Warning: Skipping traffic light {tl_id} due to missing or invalid coordinates.")
                    continue

                lanes = junction.get("incLanes").split()
                # Extract unique edge IDs from the incoming lanes.
                unique_edges = set(lane.split("_")[0] for lane in lanes)

                for edge_id in unique_edges:
                    if edge_id not in segment_id_map:
                        segment_id_map[edge_id] = segment_counter
                        segment_counter += 1
                    segment_numeric_id = segment_id_map[edge_id]

                    edge_element = root.find(f".//edge[@id='{edge_id}']")
                    if edge_element is not None:
                        lane = edge_element.find("lane") # Assuming first lane provides representative geometry.
                        if lane is not None:
                            shape = lane.get("shape")
                            points = shape.split()
                            # Use the starting point of the edge for directional calculation relative to the light.
                            edge_x, edge_y = map(float, points[0].split(","))
                            
                            position = calculate_position(tl_numeric_id, signal_x, signal_y, edge_x, edge_y)
                            direction_id = direction_id_map[position]
                            
                            writer.writerow([tl_id, tl_numeric_id, edge_id, segment_numeric_id, position, direction_id])

# --- 6. Main Simulation Loop ---
print("Starting simulation data extraction...")
# Load static edge data (speed limits, lengths) from the network file.
edge_data = load_edge_data_from_net_file(NET_FILE)
# Extract and record static traffic light connection information before the simulation begins.
extract_traffic_light_connections_with_position(NET_FILE, TRAFFIC_LIGHT_CONNECTIONS_FILE)

step = 0
while step < 7200:
    traci.simulationStep()
    step += 1
    
    # Record dynamic data at each step.
    # Note: record_segment_info captures static properties. Repeated calls within the loop
    # are redundant and can be optimized by calling it once after all segments are identified.
    record_segment_info(segment_info_writer, edge_data)
    od_count = record_od_count(step, od_writer)
    route_count = record_route_vehicle_count(step, route_writer)
    record_traffic_flow(step, traffic_writer)
    record_od_path_info(od_count, route_count, step)

    if step % 60 == 0:
        minute = step // 60
        print(f"Simulating minute {minute}...")
        # This point serves as a potential hook for an intelligent agent to process
        # collected data and select a new action (e.g., traffic light phase changes).

# --- 7. Final Data Generation and Cleanup ---
print("\nSimulation finished. Generating final mapping files and cleaning up resources...")

# Record static relationship data now that all dynamic data has been seen and processed.
record_adjacency(adjacency_writer)
generate_od_path_mapping()
generate_path_segment_mapping()

# This function remains a placeholder. Ideal implementation requires real-time
# integration into the main simulation loop for efficiency or a dedicated logging mechanism.
record_traffic_light_states(TRAFFIC_LIGHT_STATES_FILE, simulation_steps=step)

# Close all opened CSV files to ensure data persistence.
traci.close()
traffic_file.close()
od_file.close()
route_file.close()
adjacency_file.close()
od_path_info_file.close()
od_path_mapping_file.close()
path_segment_mapping_file.close()
segment_info_file.close()

print("All data extraction complete.")

# --- 8. Post-processing ---
print("\nPost-processing and sorting generated CSV files for consistency...")

def sort_csv(file_path, sort_columns):
    """
    Sorts a specified CSV file by one or more designated columns to ensure
    consistent ordering for downstream analysis.
    """
    try:
        df = pd.read_csv(file_path)
        df_sorted = df.sort_values(by=sort_columns)
        df_sorted.to_csv(file_path, index=False)
        print(f"Sorted and saved: {file_path}")
    except Exception as e:
        print(f"Error sorting {file_path}: {e}")

# Apply sorting to all generated dynamic data files.
sort_csv(TRAFFIC_FILE_PATH, ["Time(s)", "SegmentID"])
sort_csv(ROUTE_FILE_PATH, ["Time(s)", "PathID"])
# Note: TRAFFIC_LIGHT_STATES_FILE sorting is currently irrelevant as the function is a placeholder.
# sort_csv(TRAFFIC_LIGHT_STATES_FILE, ["Time(s)", "LightID"])
sort_csv(OD_FILE_PATH, ["Time(s)", "ODID"])
sort_csv(OD_PATH_INFO_FILE_PATH, ["Time(s)", "ODID", "PathID"])
sort_csv(PATH_SEGMENT_MAPPING_FILE_PATH, ["PathID", "OrderInfo"])

# --- Deduplicate and Sort Segment Information ---
print(f"Deduplicating and sorting static segment information: {SEGMENT_INFO_FILE_PATH}")
try:
    df = pd.read_csv(SEGMENT_INFO_FILE_PATH)
    # Remove redundant entries, keeping the first occurrence, then sort by SegmentID.
    df_unique = df.drop_duplicates(subset="SegmentID")
    df_sorted = df_unique.sort_values(by="SegmentID")
    df_sorted.to_csv(SEGMENT_INFO_FILE_PATH, index=False)
    print(f"Finished processing: {SEGMENT_INFO_FILE_PATH}")
except Exception as e:
    print(f"Error processing {SEGMENT_INFO_FILE_PATH}: {e}")

print("\nAll data extraction and post-processing tasks completed.")
