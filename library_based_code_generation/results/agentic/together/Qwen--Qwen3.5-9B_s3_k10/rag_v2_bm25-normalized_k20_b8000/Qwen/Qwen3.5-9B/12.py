import numpy as np
import matplotlib.pyplot as plt
from fealpy.mesh import TetrahedronMesh, MeshEntity, Mesh
from fealpy.mesh import generate_unit_cube, generate_unit_tetrahedron
from fealpy.mesh import number_of_nodes, number_of_cells, number_of_edges, number_of_faces
from fealpy.mesh import number_of_nodes_of_cells, number_of_edges_of_cells, number_of_faces_of_cells
from fealpy.mesh import number_of_boundary_nodes, number_of_boundary_edges, number_of_boundary_faces, number_of_boundary_cells
from fealpy.mesh import get_boundary_nodes, get_boundary_edges, get_boundary_faces, get_boundary_cells
from fealpy.mesh import get_barycenter, get_measure
from fealpy.mesh import get_cell_to_face, get_cell_to_cell, get_face_to_face, get_edge_to_edge
from fealpy.mesh import get_node_to_cell, get_node_to_edge, get_node_to_face

# Generate a simple tetrahedral mesh
mesh = generate_unit_tetrahedron()

# Extract entities
nodes = mesh['node']
cells = mesh['cell']
edges = mesh['edge']
faces = mesh['face']

# Calculate counts
n_nodes = number_of_nodes(mesh)
n_cells = number_of_cells(mesh)
n_edges = number_of_edges(mesh)
n_faces = number_of_faces(mesh)

print(f"Number of nodes: {n_nodes}")
print(f"Number of cells: {n_cells}")
print(f"Number of edges: {n_edges}")
print(f"Number of faces: {n_faces}")

# Store entities
entity_nodes = nodes
entity_cells = cells
entity_edges = edges
entity_faces = faces

# Calculate barycenters
barycenter_nodes = np.zeros((n_nodes, 3))
barycenter_cells = np.zeros((n_cells, 3))
barycenter_edges = np.zeros((n_edges, 3))
barycenter_faces = np.zeros((n_faces, 3))

# For nodes, barycenter is the node itself
barycenter_nodes = nodes

# For cells, edges, faces, use get_barycenter
barycenter_cells = get_barycenter(mesh, 'cell')
barycenter_edges = get_barycenter(mesh, 'edge')
barycenter_faces = get_barycenter(mesh, 'face')

# Calculate measures (volume for cells, area for faces/edges, length for edges)
measure_cells = get_measure(mesh, 'cell')
measure_edges = get_measure(mesh, 'edge')
measure_faces = get_measure(mesh, 'face')

# Store measures
entity_measure_cells = measure_cells
entity_measure_edges = measure_edges
entity_measure_faces = measure_faces

# Relationships
cell_to_face = get_cell_to_face(mesh, 'cell', 'face')
cell_to_cell = get_cell_to_cell(mesh, 'cell', 'cell')
face_to_face = get_face_to_face(mesh, 'face', 'face')
edge_to_edge = get_edge_to_edge(mesh, 'edge', 'edge')

# Boundary flags and indices
boundary_nodes = get_boundary_nodes(mesh)
boundary_edges = get_boundary_edges(mesh)
boundary_faces = get_boundary_faces(mesh)
boundary_cells = get_boundary_cells(mesh)

# Create boundary flag arrays
node_boundary_flag = np.zeros(n_nodes, dtype=bool)
edge_boundary_flag = np.zeros(n_edges, dtype=bool)
face_boundary_flag = np.zeros(n_faces, dtype=bool)
cell_boundary_flag = np.zeros(n_cells, dtype=bool)

node_boundary_flag[boundary_nodes] = True
edge_boundary_flag[boundary_edges] = True
face_boundary_flag[boundary_faces] = True
cell_boundary_flag[boundary_cells] = True

# Plotting
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot nodes
ax.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], c='blue', s=10, label='Nodes')
for i, (x, y, z) in enumerate(nodes):
    ax.text(x, y, z, f'{i}', fontsize=8, color='red')

# Plot edges
for i, (x0, y0, z0, x1, y1, z1) in enumerate(edges):
    ax.plot([x0, x1], [y0, y1], [z0, z1], c='gray', alpha=0.5)
    if edge_boundary_flag[i]:
        ax.plot([x0, x1], [y0, y1], [z0, z1], c='red', alpha=0.7)

# Plot faces
for i, (x0, y0, z0, x1, y1, z1, x2, y2, z2, x3, y3, z3) in enumerate(faces):
    ax.plot_trisurf([x0, x1, x2, x3], [y0, y1, y2, y3], [z0, z1, z2, z3],
                    vertices=[[x0, y0, z0], [x1, y1, z1], [x2, y2, z2], [x3, y3, z3]],
                    color='lightblue', alpha=0.3)
    if face_boundary_flag[i]:
        ax.plot_trisurf([x0, x1, x2, x3], [y0, y1, z0], [y0, y1, z1], [y0, y1, z2], [y0, y1, z3],
                        vertices=[[x0, y0, z0], [x1, y1, z1], [x2, y2, z2], [x3, y3, z3]],
                        color='orange', alpha=0.5)

# Plot cells
for i, (x0, y0, z0, x1, y1, z1, x2, y2, z2, x3, y3, z3, x4, y4, z4) in enumerate(cells):
    ax.plot_trisurf([x0, x1, x2, x3, x4], [y0, y1, y2, y3, y4], [z0, z1, z2, z3, z4],
                    vertices=[[x0, y0, z0], [x1, y1, z1], [x2, y2, z2], [x3, y3, z3], [x4, y4, z4]],
                    color='lightgreen', alpha=0.2)
    if cell_boundary_flag[i]:
        ax.plot_trisurf([x0, x1, x2, x3, x4], [y0, y1, y2, y3, y4], [z0, z1, z2, z3, z4],
                        vertices=[[x0, y0, z0], [x1, y1, z1], [x2, y2, z2], [x3, y3, z3], [x4, y4, z4]],
                        color='yellow', alpha=0.5)

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.legend()
plt.title('Tetrahedral Mesh with Indices and Boundary Flags')
plt.show()