import os
import tempfile
import shutil
from pyaedt import SIwave

# Create a temporary directory for the project
temp_dir = tempfile.mkdtemp()
project_path = os.path.join(temp_dir, "DCIR_Analysis")
os.makedirs(project_path, exist_ok=True)

# Initialize SIwave project
app = SIwave(project_path=project_path, is_project_file=False)

# Download example board into EDB
app.dcir_example_project()

# Create pin groups for VRM
app.pin_groups("VRM_Positive", "VRM_Negative")

# Create voltage source between VRM pin groups
app.create_voltage_source_on_pin("VRM_Positive", "VRM_Negative")

# Create pin groups for Sink
app.pin_groups("Sink_Positive", "Sink_Negative")

# Create current source between Sink pin groups
app.create_current_source_on_pin("Sink_Positive", "Sink_Negative")

# Add SIwave DCIR analysis
app.add_dcir_analysis()

# Save and close EDB
app.save_project()
app.close_project()

# Launch AEDT and open the project
app = SIwave(project_path=project_path, is_project_file=False)
app.launch_aedt()

# Perform DCIR analysis
app.run_dcir_analysis()

# Retrieve and print loop resistance
loop_resistance = app.get_dcir_element_data_loop_resistance()
print(f"Loop Resistance: {loop_resistance}")

# Retrieve and print current source information
current_source_data = app.get_dcir_element_data_current_source()
print(f"Current Source Data: {current_source_data}")

# Retrieve and print via information
via_data = app.get_dcir_element_data_via()
print(f"Via Data: {via_data}")

# Retrieve and print voltage from solution data
voltage_data = app.get_dcir_solution_data()
print(f"Voltage Data: {voltage_data}")

# Close project and release desktop
app.close_project()
app.get_version_and_release()

# Clean up temporary directory
shutil.rmtree(temp_dir, ignore_errors=True)