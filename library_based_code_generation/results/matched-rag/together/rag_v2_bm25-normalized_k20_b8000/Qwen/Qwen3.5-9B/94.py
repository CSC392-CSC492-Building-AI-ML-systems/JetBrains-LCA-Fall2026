import os
import tempfile
import shutil
from pyaedt import Edb, Hfss

# Initialize EDB project
edb = Edb("DCIR_Analysis", project_name="DCIR_Project")

# Create a temporary directory for the example board
temp_dir = tempfile.mkdtemp()
example_board_path = os.path.join(temp_dir, "example_board.aedb")

# Download an example board into EDB
edb.download_example_board(example_board_path)

# Create pin groups for VRM positive and negative pins
edb.create_pin_group("VRM_Positive", "VRM_Positive_Pins")
edb.create_pin_group("VRM_Negative", "VRM_Negative_Pins")

# Create pin groups for sink component positive and negative pins
edb.create_pin_group("Sink_Positive", "Sink_Positive_Pins")
edb.create_pin_group("Sink_Negative", "Sink_Negative_Pins")

# Create a voltage source between VRM pin groups
edb.create_voltage_source_on_pin("VRM_Positive", "VRM_Negative")

# Create a current source between sink pin groups
edb.create_current_source_on_pin("Sink_Positive", "Sink_Negative")

# Add SIwave DCIR analysis
edb.add_dcir_analysis()

# Save and close EDB
edb.save_project()
edb.close_project()

# Launch AEDT and import the configured EDB
aedt = Hfss()
aedt.launch_aedt()
aedt.import_edb(example_board_path)

# Perform DCIR analysis
aedt.run_dcir_analysis()

# Retrieve and print loop resistance
loop_resistance = aedt.get_dcir_element_data_loop_resistance()
print(f"Loop Resistance: {loop_resistance}")

# Retrieve and print current source information
current_source_data = aedt.get_dcir_element_data_current_source()
print(f"Current Source Data: {current_source_data}")

# Retrieve and print via information
via_data = aedt.get_dcir_element_data_via()
print(f"Via Data: {via_data}")

# Retrieve and print voltage from DCIR solution data
voltage_data = aedt.get_dcir_solution_data()
print(f"Voltage Data: {voltage_data}")

# Close the AEDT project and release the desktop
aedt.close_project()
aedt.get_version_and_release()

# Clean up temporary directory
shutil.rmtree(temp_dir)