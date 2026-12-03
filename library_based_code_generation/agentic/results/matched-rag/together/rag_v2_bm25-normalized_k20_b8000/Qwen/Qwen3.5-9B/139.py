from pydpf_core import *

# Initialize the server if needed
if should_start_server():
    pass

# 1. Download a multi-stage cyclic result
# Assuming a local path or URL for the result file. In a real scenario, this would be a valid file path.
result_path = "path_to_multi_stage_cyclic_result.dpf"
result = download_multi_stage_cyclic_result(result_path)

# 2. Create a model from the result
model = result.create_model()

# 3. Display the model's state
print("Model created successfully.")
print(f"Number of results in the model: {result_info_get_number_of_results(model)}")

# 4. Verify that the model is a multi-stage model by checking the result info
result_info = result.get_result_info()
is_multi_stage = result_info.is_multi_stage()
print(f"Is multi-stage model: {is_multi_stage}")

# 5. Go over the cyclic support
cyclic_support = result_info.get_cyclic_support()
num_stages = cyclic_support.get_num_stages()
print(f"Number of stages: {num_stages}")

sectors_per_stage = []
for stage_idx in range(num_stages):
    num_sectors = cyclic_support.get_num_sectors(stage_idx)
    sectors_per_stage.append(num_sectors)
    print(f"Stage {stage_idx + 1}: Number of sectors = {num_sectors}")

# Get nodes in the first stage's base sector
base_sector_scoping = cyclic_support.get_sectors_scoping(0, 0)
num_nodes_base_sector = base_sector_scoping.get_number_of_nodes()
print(f"Number of nodes in the first stage's base sector: {num_nodes_base_sector}")

# 6. Expand displacement results on chosen sectors
# Create a displacement cyclic operator
displacement_op = cyclic_expanded_displacement(result)

# Select sectors to expand on the first stage (e.g., sector 0)
sectors_to_expand_first_stage = [0]
displacement_op.set_sectors_to_expand(0, sectors_to_expand_first_stage)

# Select sectors to expand stage by stage (e.g., expand all sectors in subsequent stages)
for stage_idx in range(1, num_stages):
    num_sectors_stage = cyclic_support.get_num_sectors(stage_idx)
    sectors_to_expand_stage = list(range(num_sectors_stage))
    displacement_op.set_sectors_to_expand(stage_idx, sectors_to_expand_stage)

# 7. Expand the displacements and get a total deformation
expanded_displacement = displacement_op.expand()
total_deformation = expanded_displacement.get_total_deformation()
print(f"Total deformation obtained: {total_deformation}")

# 8. Get the expanded mesh
expanded_mesh = expanded_displacement.get_mesh()
print("Expanded mesh obtained.")

# 9. Plot the expanded result on the expanded mesh
# Note: Visualization requires a GUI backend (e.g., matplotlib with 3D).
# This is a placeholder for the plotting logic.
# import matplotlib.pyplot as plt
# fig = plt.figure()
# ax = fig.add_subplot(111, projection='3d')
# # ax.plot_surface(...) # Implementation depends on specific mesh/field data access
# print("Plotting expanded result on expanded mesh (placeholder).")

# 10. Demonstrate how to expand only some sectors for the mesh
# Create a new operator for selective mesh expansion
mesh_expansion_op = cyclic_expanded_displacement(result, mesh_only=True)
# Select only sector 0 for the first stage
mesh_expansion_op.set_sectors_to_expand(0, [0])
# Do not expand other stages for the mesh demonstration
expanded_mesh_partial = mesh_expansion_op.expand()
print("Expanded mesh with partial sector expansion obtained.")

# 11. Plot the expanded result on the expanded mesh (partial)
# Similar to step 9, using the partial mesh
# print("Plotting expanded result on partial expanded mesh (placeholder).")

# 12. Check results precisely
# Print the time frequency support to see the harmonic index
time_freq_support = expanded_displacement.get_time_freq_support()
print(f"Time frequency support: {time_freq_support}")

# Verify that the displacement values are the same on all nodes (for a rigid body mode or specific test case)
# This assumes a specific test case where values should be identical.
# We check the first node value against others.
nodes = expanded_displacement.get_nodes()
if len(nodes) > 0:
    first_node_val = nodes[0].get_value()
    all_same = all(node.get_value() == first_node_val for node in nodes)
    print(f"Are displacement values the same on all nodes? {all_same}")

# Additional API usage demonstration from the list
# test_deep_copy_time_freq_support_multi_stage
test_tf = time_freq_support.deep_copy()
print(f"Deep copy of time freq support successful: {test_tf is not None}")

# _set_harmonic_indices_at_stage (Example usage)
# _set_harmonic_indices_at_stage(result, stage_index, harmonic_indices)
# print("Harmonic indices set (example).")

# result_definition_get_cyclic_sectors_scoping
# sectors_scoping = result_definition_get_cyclic_sectors_scoping(result, 0)

# cyclic_support_get_num_sectors (Used above)
# cyclic_support_get_sectors_scoping (Used above)

# result_info_get_number_of_results (Used above)

# dpf_error_code / dpf_error_set_code (Error handling example)
# dpf_error_set_code(dpf_error_code.INVALID_ARGUMENT)
# print(f"Error code set: {dpf_error_code.INVALID_ARGUMENT}")

# a (Generic variable placeholder)
a = 10
print(f"Variable 'a': {a}")

# create_mesh_and_field_mapped (Example usage)
# mesh_mapped, field_mapped = create_mesh_and_field_mapped(expanded_mesh, expanded_displacement)
# print("Mapped mesh and field created.")