import porepy as pp
import numpy as np
import csv

def add_data(grid_bucket, domain):
    """
    Define permeability, apertures, and boundary conditions for a given grid bucket and domain.
    """
    # Define permeability (isotropic for simplicity)
    k = np.ones((grid_bucket.dim, grid_bucket.dim)) * 1e-12  # m^2
    
    # Define apertures (for fracture networks, typically)
    apertures = np.ones(grid_bucket.num_cells) * 1e-4  # m
    
    # Assign to grid bucket
    grid_bucket.set_data("permeability", k)
    grid_bucket.set_data("aperture", apertures)
    
    # Set boundary conditions (example: Dirichlet on left/right, Neumann on top/bottom)
    # This is a simplified example; actual BCs depend on the problem setup
    grid_bucket.set_boundary_condition("left", "pressure", "dirichlet", 1.0)
    grid_bucket.set_boundary_condition("right", "pressure", "dirichlet", 0.0)
    grid_bucket.set_boundary_condition("top", "pressure", "neumann", 0.0)
    grid_bucket.set_boundary_condition("bottom", "pressure", "neumann", 0.0)

def plot_over_line(grid_bucket, line_points, variable="pressure"):
    """
    Plot values over a line in a grid bucket.
    """
    # Find cells intersected by the line
    intersected_cells = grid_bucket.find_cells_intersecting(line_points)
    
    # Extract values
    values = grid_bucket.get_data(intersected_cells, variable)
    
    # Create output data
    output_data = np.column_stack([line_points, values])
    
    return output_data

# Set tolerance and mesh size parameters
tolerance = 1e-6
mesh_size = 0.01

# Define domain
domain = pp.Domain([0, 0, 0], [1, 1, 1])

# Import grid bucket from CSV (simulated here with a simple grid)
# In a real scenario, you would load from a CSV file
grid_bucket = pp.GridBucket(domain, mesh_size)

# Compute geometry
grid_bucket.compute_geometry()

# Coarsen the grid
grid_bucket.coarsen(2)

# Assign node ordering
grid_bucket.assign_node_ordering()

# Add data to the grid bucket
add_data(grid_bucket, domain)

# Define solver
solver = pp.DualVEMMixDim()

# Compute matrix and right-hand side
matrix, rhs = solver.assemble_in_bucket(grid_bucket)

# Solve the system
solution = np.linalg.solve(matrix, rhs)

# Split the solution
pressure = solution[::2]
discharge = solution[1::2]

# Project discharge
discharge_projected = grid_bucket.project_discharge(discharge)

# Export to VTK
pp.GmshGridBucketWriter(grid_bucket).write("grid_bucket.vtk", {"pressure": pressure, "discharge": discharge_projected})

# Define bounding box and points
bounding_box = pp.Box([0, 0, 0], [1, 1, 1])
num_points = 100

# Create points along x and y axes
x_line_points = np.linspace(0, 1, num_points).reshape(-1, 1)
y_line_points = np.linspace(0, 1, num_points).reshape(-1, 1)

# Plot pressure along lines
x_line_data = plot_over_line(grid_bucket, x_line_points, "pressure")
y_line_data = plot_over_line(grid_bucket, y_line_points, "pressure")

# Save to CSV
with open("pressure_x.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow(["x", "pressure"])
    writer.writerows(x_line_data)

with open("pressure_y.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow(["y", "pressure"])
    writer.writerows(y_line_data)

# Print diameter and cell counts
diameter = np.linalg.norm(domain.bounding_box[1] - domain.bounding_box[0])
num_cells_2d = grid_bucket.num_cells_2d
num_cells_1d = grid_bucket.num_cells_1d

print(f"Diameter: {diameter}")
print(f"Number of cells in 2D: {num_cells_2d}")
print(f"Number of cells in 1D: {num_cells_1d}")