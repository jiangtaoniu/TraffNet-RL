"""
SUMO Traffic Demand Generation Script - Step 2: Generate Route Files via DUA

Core Purpose:
This script leverages SUMO's `duaIterate.py` tool to perform Dynamic User Assignment (DUA).
DUA is an iterative simulation process where simulated drivers dynamically choose routes to
achieve a network equilibrium, preventing unilateral travel time improvements. This procedure
generates a comprehensive set of route choices for pre-defined trips, which is crucial for
establishing realistic and reliable traffic flow simulations. It utilizes `os.system` to
interface with the external SUMO DUA tool.

Workflow:
1.  Define essential paths for the SUMO network, trip files, and output directories.
2.  Configure critical parameters for the DUA process, including iteration limits and
    convergence criteria.
3.  Construct the command-line arguments required to execute the `duaIterate.py` script.
4.  Execute the DUA process, typically within a designated output folder to manage generated files.
5.  Report on the execution's outcome, including total processing time and any encountered errors.
"""
import os
import time

# --- Configuration ---
# TODO: This path must be configured to your local SUMO installation directory.
SUMO_INSTALL_PATH = "D:/Environment/SUMO"

# Input and output files
net_file = "0_TraffNetTSC-s-Completed.net.xml"
trips_file = "1_od_map.odtrips.xml"
output_base_dir = "2_iterations_Path_Output"
log_file = os.path.abspath(os.path.join(output_base_dir, "dua_iterate.log"))

# Path to the duaIterate.py script, located within the SUMO tools directory.
dua_iterate_script = os.path.join(SUMO_INSTALL_PATH, "tools/assign/duaIterate.py")

# Ensure the output directory exists; create it if necessary.
if not os.path.exists(output_base_dir):
    os.makedirs(output_base_dir)

# --- DUA Iteration Parameters ---
first_step = 0
last_step = 10
convergence_iterations = 10  # Number of iterations used for convergence calculation
max_convergence_deviation = 0.1 # Maximum allowed deviation for convergence

# Record the start time for performance measurement.
start_time = time.time()

# --- Build and Execute the duaIterate Command ---
# Note: Paths for net_file and trips_file are specified relative to the output directory
# because the script's working directory is changed prior to the DUA execution.
dua_iterate_command = (
    f"python {dua_iterate_script} "
    f"-n ../{net_file} "
    f"-t ../{trips_file} "
    f"--first-step {first_step} "
    f"--last-step {last_step} "
    f"--convergence-iterations {convergence_iterations} "
    f"--max-convergence-deviation {max_convergence_deviation} "
    f"--max-alternatives 30 "
    f"--log {log_file} "
    f"--router-verbose"
)

# Temporarily change to the output directory to run the DUA command.
print(f"Changing directory to: {output_base_dir}")
print(f"Executing DUA command: {dua_iterate_command}")
# Execute the external SUMO DUA tool using os.system.
exit_code = os.system(dua_iterate_command)

# Return to the original directory after command execution.
os.chdir("..")

# Record end time and calculate total duration.
end_time = time.time()
total_time = end_time - start_time

# --- Report Results ---
if exit_code != 0:
    print("\nError: duaIterate.py execution failed. Please check the command and parameters.")
else:
    print("\nDynamic User Assignment complete. Route files have been generated.")
    print(f"  Total iterations: {last_step - first_step + 1}")
    print(f"  Total execution time: {total_time:.2f} seconds")
