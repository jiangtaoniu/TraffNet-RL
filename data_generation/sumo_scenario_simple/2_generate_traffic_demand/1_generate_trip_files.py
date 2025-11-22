"""
SUMO Traffic Demand Generation Script - Step 1: Create TAZ, OD Matrix, and Trips

Core Purpose:
This script automates the generation of traffic demand for a SUMO simulation using `sumolib`.
It follows a three-step process to produce essential input files:
1.  **TAZ Generation:** Each edge in the input network is defined as a Traffic Assignment Zone (TAZ).
    These TAZs are assigned numeric IDs for compatibility with SUMO tools.
2.  **OD Matrix Creation:** A stochastic Origin-Destination (OD) matrix is generated, quantifying
    the vehicular demand between pairs of TAZs over a specified simulation interval.
3.  **Trip Generation:** SUMO's 'od2trips' tool is invoked to convert the abstract OD matrix into a
    concrete set of individual vehicle trips (`.trips.xml` format), suitable for direct simulation.

This systematic process is fundamental for establishing realistic and controllable traffic patterns
within a SUMO-based simulation environment.
"""
import sumolib
import random
import os

# --- Configuration ---
net_file = "0_TraffNetTSC-s-Completed.net.xml"
taz_file = "1_map.taz.xml"
od_matrix_file = "1_map.od"  # Output file for the Origin-Destination matrix in .od format
trips_file = "1_od_map.odtrips.xml"
num_od_pairs = 200  # Number of random Origin-Destination pairs to generate traffic for

# --- Step 1: Generate TAZ (Traffic Assignment Zones) File ---

# Load the network file using sumolib to access its topological data.
net = sumolib.net.readNet(net_file)
edges = list(net.getEdges())

# Map each network edge to a unique, numeric TAZ ID for simplified processing
# and compatibility with SUMO's 'od2trips' tool.
taz_dict = {} # Stores a mapping from numeric TAZ ID to the corresponding sumolib edge object.
next_id = 0

for edge in edges:
    taz_id = str(next_id)
    taz_dict[taz_id] = edge
    next_id += 1

# Write the TAZ definitions to an XML file (`.taz.xml` format).
with open(taz_file, "w") as f:
    f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
    f.write(
        '<additional xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/additional_file.xsd">\n')

    for taz_id, edge in taz_dict.items():
        # Utilize the geometric shape of the edge to define the TAZ boundary.
        shape_points = edge.getShape()
        shape = " ".join([f"{x},{y}" for x, y in shape_points])

        f.write(f'  <taz id="{taz_id}" shape="{shape}" color="red">\n')
        # Assign the edge itself as both the source and sink for trips originating from or
        # destined for this TAZ, simplifying the trip generation process.
        edge_id = edge.getID()
        f.write(f'    <tazSource id="{edge_id}" weight="1.00"/>\n')
        f.write(f'    <tazSink id="{edge_id}" weight="1.00"/>\n')
        f.write(f'  </taz>\n')
    f.write('</additional>\n')

print(f"Successfully generated TAZ file: {taz_file}")

# --- Step 2: Generate OD Matrix File ---
# This section constructs the Origin-Destination matrix, specifying the number of vehicles
# traveling between each origin TAZ and destination TAZ.
taz_ids = list(taz_dict.keys())

with open(od_matrix_file, "w") as f:
    # Write the standard header for SUMO's native .od file format.
    f.write("$O;D2\n")
    f.write("* From-Time  To-Time\n")
    f.write("0.00 3600.00\n") # Define the time interval (e.g., 1 hour) for which trips are generated.
    f.write("* Factor\n")
    f.write("1.00\n\n")

    # Populate the OD matrix with randomly generated origin-destination pairs and trip counts.
    for _ in range(num_od_pairs):
        origin_taz = random.choice(taz_ids)
        destination_taz = random.choice(taz_ids)
        if origin_taz != destination_taz: # Ensure origin and destination TAZs are distinct.
            num_trips = random.randint(80, 180) # Stochastic number of trips for the OD pair.
            f.write(f"{origin_taz} {destination_taz} {num_trips}\n")

print(f"Successfully generated OD matrix file: {od_matrix_file}")

# --- Step 3: Generate Trip File using od2trips ---
# This command invokes the SUMO utility 'od2trips' to convert the abstract OD matrix
# into a detailed list of individual vehicle trips (.trips.xml file).
# Note: This step uses `os.system` to execute an external SUMO command-line tool.
od2trips_command = f"od2trips -n {taz_file} -d {od_matrix_file} -o {trips_file}"
print(f"Executing command: {od2trips_command}")
os.system(od2trips_command)

print(f"TAZ, OD matrix, and trip files have been successfully generated.")
