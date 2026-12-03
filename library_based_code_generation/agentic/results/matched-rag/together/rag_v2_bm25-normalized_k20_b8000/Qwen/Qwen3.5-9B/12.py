import numpy as np
import matplotlib.pyplot as plt
from fealpy.mesh import Mesh, TetrahedronMesh, TriangleMesh
from fealpy.mesh import get_boundary_nodes, get_boundary_edges, get_boundary_faces, get_boundary_cells
from fealpy.mesh import number_of_nodes, number_of_cells, number_of_edges, number_of_faces
from fealpy.mesh import number_of_nodes_of_cells, number_of_edges_of_cells, number_of_faces_of_cells
from fealpy.mesh import number_of_edges_of_faces, number_of_vertices_of_cells
from fealpy.mesh import get_gauss_point_and_weight

# Create a simple tetrahedron mesh
# Define vertices
vertices = np.array([
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0]
])

# Define cells (tetrahedrons)
# Each cell is defined by 4 vertices indices
cells = np.array([
    [0, 1, 2, 3]
])

# Create the mesh
mesh = TetrahedronMesh(vertices, cells)

# Calculate number of entities
num_nodes = number_of_nodes(mesh)
num_cells = number_of_cells(mesh)
num_edges = number_of_edges(mesh)
num_faces = number_of_faces(mesh)

print(f"Number of nodes: {num_nodes}")
print(f"Number of cells: {num_cells}")
print(f"Number of edges: {num_edges}")
print(f"Number of faces: {num_faces}")

# Store entities
nodes = mesh.nodes
cells = mesh.cells
edges = mesh.edges
faces = mesh.faces

# Calculate barycenter coordinates
node_barycenters = np.mean(nodes, axis=1)
cell_barycenters = np.mean(cells, axis=1)
edge_barycenters = np.mean(edges, axis=1)
face_barycenters = np.mean(faces, axis=1)

# Calculate measure (volume for cells, area for faces, length for edges)
cell_measures = np.linalg.norm(np.cross(nodes[cells[:, 1]] - nodes[cells[:, 0]], 
                                   nodes[cells[:, 2]] - nodes[cells[:, 0]]) * 
                               (nodes[cells[:, 3]] - nodes[cells[:, 0]]), axis=1) / 6.0
face_measures = np.linalg.norm(np.cross(nodes[faces[:, 1]] - nodes[faces[:, 0]], 
                                        nodes[faces[:, 2]] - nodes[faces[:, 0]]), axis=1) / 2.0
edge_measures = np.linalg.norm(nodes[edges[:, 1]] - nodes[edges[:, 0]], axis=1)

# Store relationships
# Cell to cell (adjacency)
cell_to_cell = mesh.cell_to_cell
# Cell to face
cell_to_face = mesh.cell_to_face
# Cell to edge
cell_to_edge = mesh.cell_to_edge
# Cell to node
cell_to_node = mesh.cell_to_node

# Boundary flags
boundary_nodes = get_boundary_nodes(mesh)
boundary_edges = get_boundary_edges(mesh)
boundary_faces = get_boundary_faces(mesh)
boundary_cells = get_boundary_cells(mesh)

# Indices of boundary entities
boundary_node_indices = np.where(boundary_nodes)[0]
boundary_edge_indices = np.where(boundary_edges)[0]
boundary_face_indices = np.where(boundary_faces)[0]
boundary_cell_indices = np.where(boundary_cells)[0]

# Plot the mesh
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='3d')

# Plot nodes
ax.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], c='blue', s=50, label='Nodes')
for i, (x, y, z) in enumerate(nodes):
    ax.text(x, y, z, f'{i}', fontsize=8, color='red')

# Plot edges
for i, (x1, y1, z1), (x2, y2, z2) in enumerate(zip(edges[:, 0], edges[:, 1], edges[:, 2])):
    ax.plot([x1, x2], [y1, y2], [z1, z2], 'g-', alpha=0.5)
    if i in boundary_edge_indices:
        ax.plot([x1, x2], [y1, y2], [z1, z2], 'r-', linewidth=2)

# Plot faces
for i, (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) in enumerate(zip(faces[:, 0], faces[:, 1], faces[:, 2])):
    ax.plot_trisurf([x1, x2, x3], [y1, y2, y3], [z1, z2, z3], color='orange', alpha=0.3)
    if i in boundary_face_indices:
        ax.plot_trisurf([x1, x2, x3], [y1, y2, y3], [z1, z2, z3], color='yellow', alpha=0.5)

# Plot cells
for i, (x1, y1, z1), (x2, y2, z2), (x3, y3, z3), (x4, y4, z4) in enumerate(zip(cells[:, 0], cells[:, 1], cells[:, 2], cells[:, 3])):
    ax.plot_trisurf([x1, x2, x3, x4], [y1, y2, y3, y4], [z1, z2, z3, z4], color='cyan', alpha=0.2)
    if i in boundary_cell_indices:
        ax.plot_trisurf([x1, x2, x3, x4], [y1, y2, y3, y4], [z1, z2, z3, z4], color='magenta', alpha=0.5)

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.legend()
plt.title('Tetrahedron Mesh with Indices')
plt.show()