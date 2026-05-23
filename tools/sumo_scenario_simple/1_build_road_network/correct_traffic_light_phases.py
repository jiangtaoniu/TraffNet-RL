"""
SUMO Network Programmatic Generation Script - Step 3: Standardize Traffic Light Phases

Core Purpose:
This script processes a SUMO network file to standardize the traffic light signal phases
for different types of intersections. It identifies intersections as 2-way, 3-way, or 4-way
based on the number of incoming lanes and applies a predefined, consistent set of signal
phases to each category. This is crucial for creating a predictable and uniform traffic
control environment for simulation.

Workflow:
1.  Parse the input '.net.xml' file.
2.  Define standard signal phase programs for 2-way, 3-way, and 4-way intersections.
3.  Iterate through all <junction> elements of type 'traffic_light'.
4.  Count the number of incoming lanes ('incLanes') for each traffic light junction to
    determine its type (e.g., 12 lanes = 4-way, 9 lanes = 3-way).
5.  Categorize each traffic light ID into the appropriate intersection type list.
6.  Iterate through all <tlLogic> elements in the file.
7.  For each traffic light, select the appropriate standard phase program based on its
    previously identified intersection type.
8.  Remove all existing <phase> elements from the <tlLogic> element.
9.  Insert the new, standardized <phase> elements.
10. Write the fully updated network structure to a new output file.
"""
from xml.etree import ElementTree as ET

# File paths
file_path = '3_5_2TraffNetTSC-s-Completed-remove two segment-backup.net.xml'
output_path = '3_TraffNetTSC-s-Completed.net.xml'

# Load the XML file
tree = ET.parse(file_path)
root = tree.getroot()

# --- Standard Traffic Light Phase Definitions ---
four_intersection_phases = [
    {'duration': '60', 'state': 'gGrgrrgGrgrr'},  # Phase 1: East-West Straight
    {'duration': '60', 'state': 'grrgGrgrrgGr'},  # Phase 2: North-South Straight
    {'duration': '60', 'state': 'grGgrrgrGgrr'},  # Phase 3: East-West Left Turn
    {'duration': '60', 'state': 'grrgrGgrrgrG'},  # Phase 4: North-South Left Turn
]

three_intersection_phases = [
    {'duration': '60', 'state': 'GGGGGrrrr'},  # Phase 1: East-West Straight
    {'duration': '60', 'state': 'rrrGGGrrr'},  # Phase 2: North-South Straight
    {'duration': '60', 'state': 'GrrGGrGGG'},  # Phase 3: East-West & North-South Left Turns
]

two_intersection_phases = [
    {'duration': '60', 'state': 'GGGGGG'},  # Phase 1: All directions straight/through
]

# --- Intersection Categorization ---
# Dictionaries to store information about different intersection types.
two_way_intersections = []
three_way_intersections = []
four_way_intersections = []

# First, iterate through all junctions to categorize them by size.
for junction in root.findall("junction"):
    if junction.get("type") == "traffic_light":
        junction_id = junction.get("id")
        # Get all incoming lanes and count them to determine the intersection type.
        inc_lanes = junction.get("incLanes", "").split()
        num_inc_lanes = len(inc_lanes)

        # Classify the intersection based on the number of incoming lanes.
        # Assumes 3 lanes per incoming road.
        if num_inc_lanes == 6:  # 2-way intersection (2 roads * 3 lanes/road)
            two_way_intersections.append(junction_id)
        elif num_inc_lanes == 9: # 3-way intersection (3 roads * 3 lanes/road)
            three_way_intersections.append(junction_id)
        elif num_inc_lanes == 12: # 4-way intersection (4 roads * 3 lanes/road)
            four_way_intersections.append(junction_id)

# Print statistical information about the categorized intersections.
print("Traffic Light Junction Statistics:")
if two_way_intersections:
    print(f"  - 2-Way Intersections (6 incLanes): {len(two_way_intersections)}")
    print(f"    Junction IDs: {', '.join(two_way_intersections)}")
if three_way_intersections:
    print(f"  - 3-Way Intersections (9 incLanes): {len(three_way_intersections)}")
    print(f"    Junction IDs: {', '.join(three_way_intersections)}")
if four_way_intersections:
    print(f"  - 4-Way Intersections (12 incLanes): {len(four_way_intersections)}")
    print(f"    Junction IDs: {', '.join(four_way_intersections)}")

# --- Update Traffic Light Logic ---
# Now, iterate through the tlLogic elements and apply the correct phases.
for tl_logic in root.findall("tlLogic"):
    tl_id = tl_logic.get("id")

    # Select the appropriate phase definition based on the intersection type.
    if tl_id in three_way_intersections:
        selected_phases = three_intersection_phases
    elif tl_id in four_way_intersections:
        selected_phases = four_intersection_phases
    elif tl_id in two_way_intersections:
         selected_phases = two_intersection_phases
    else:
        # Skip if the intersection type is not recognized.
        continue

    # Remove all existing phase definitions from the tlLogic element.
    for phase in tl_logic.findall("phase"):
        tl_logic.remove(phase)

    # Add the new, standardized phases.
    for phase_data in selected_phases:
        phase_element = ET.SubElement(tl_logic, "phase")
        phase_element.set("duration", phase_data["duration"])
        phase_element.set("state", phase_data["state"])

# --- Save the Modified XML File ---
try:
    tree.write(output_path, encoding="UTF-8", xml_declaration=True)
    print(f"Successfully updated traffic light phases and saved to: {output_path}")
except Exception as e:
    print(f"Error saving file: {e}")
