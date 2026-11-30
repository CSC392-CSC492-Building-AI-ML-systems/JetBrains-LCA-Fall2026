from pydpf.core import *

# Define input parameters
input_file = "input.dpf"
result_file = "result.dpf"
volume_threshold = 0.001  # Minimum volume threshold in m^3

# Create the model
model = Model(input_file)

# Get all node IDs to determine minimum surrounding elements for volume calculation
node_ids = model.get_node_ids()
min_surrounding_elements = 10  # Example heuristic; adjust based on mesh density

# Read volume by element and find minimum list of elements by node
element_volumes = model.get_element_volumes()
element_node_map = model.get_element_node_map()

# Filter elements based on volume threshold
valid_elements = []
for elem_id, vol in element_volumes.items():
    if vol > volume_threshold:
        valid_elements.append(elem_id)

# Create workflow to compute equivalent stress averaged on elements
workflow = Workflow()

# Add operator to compute equivalent stress on elements
eq_stress_op = Operator("compute_equivalent_stress", inputs={"field": fieldA}, outputs={"stress": valueA})
workflow.add_operator(eq_stress_op)

# Apply dot product with volume
dot_op = Operator("dot_product", inputs={"stress": valueA, "volume": elemental_volume}, outputs={"weighted_stress": valueA})
workflow.add_operator(dot_op)

# Sum up weighted stresses
sum_op = Operator("sum", inputs={"data": valueA}, outputs={"total_weighted_stress": valueA})
workflow.add_operator(sum_op)

# Calculate total volume
total_vol_op = Operator("sum", inputs={"data": elemental_volume}, outputs={"total_volume": valueA})
workflow.add_operator(total_vol_op)

# Compute average stress (total_weighted_stress / total_volume)
avg_stress_op = Operator("divide", inputs={"numerator": valueA, "denominator": valueA}, outputs={"avg_stress": valueA})
workflow.add_operator(avg_stress_op)

# Execute workflow
workflow.execute()

# Plot equivalent elemental stress and volume averaged elemental equivalent stress
test_field_elemental_plot(model, "equivalent_stress", "avg_equivalent_stress")

# Use the operator with the same algorithm that has been implemented
final_avg_stress = avg_stress_op.get_output("avg_stress")
print(f"Average Elemental Stress: {final_avg_stress}")