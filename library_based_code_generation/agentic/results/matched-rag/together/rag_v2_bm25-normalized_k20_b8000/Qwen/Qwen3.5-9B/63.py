from pydpf.core import *
from pydpf.core import __generate_code
import matplotlib.pyplot as plt

# Create a model targeting a given result file
model = Model("result_file.dpf")

# Get all node IDs in the model
node_ids = model.get_node_ids()

# Find the minimum amount of surrounding elements to get a minimum volume
min_surrounding_elements = 10  # Example threshold

# Read the volume by element
element_volumes = model.get_element_volumes()

# Find the minimum list of elements by node to get the volume check
min_elements_by_node = []
for node_id in node_ids:
    surrounding_elements = model.get_surrounding_elements(node_id)
    if len(surrounding_elements) >= min_surrounding_elements:
        min_elements_by_node.append(node_id)

# Create a workflow to compute equivalent stress averaged on elements
workflow = Workflow()

# Apply dot product seqv.volume
seqv = model.get_equivalent_stress()
dot_product = seqv.dot(element_volumes)

# Sum up those on the list of elements
sum_stress = dot_product.sum(min_elements_by_node)

# Divide this sum by the total volume on these elements
total_volume = sum(element_volumes.get_values(min_elements_by_node))
average_stress = sum_stress / total_volume

# Plot equivalent elemental stress and volume averaged elemental equivalent stress
plt.figure()
plt.plot(seqv.get_values(), label='Equivalent Elemental Stress')
plt.plot(average_stress, label='Volume Averaged Equivalent Stress')
plt.legend()
plt.show()

# Use the operator with the same algorithm that has been implemented
operator = Operator("average_elemental_stress", algorithm=workflow)