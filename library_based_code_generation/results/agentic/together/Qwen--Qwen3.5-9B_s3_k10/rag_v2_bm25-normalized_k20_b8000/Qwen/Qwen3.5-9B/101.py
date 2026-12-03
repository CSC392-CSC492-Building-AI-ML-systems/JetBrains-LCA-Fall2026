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
    grid_bucket.set_boundary_condition("pressure", "left", "dirichlet", 1.0)
    grid_bucket.set_boundary_condition("pressure", "right", "dirichlet", 0.0)
    grid_bucket.set_boundary_condition("pressure", "top", "neumann", 0.0)
    grid_bucket.set_boundary_condition("pressure", "bottom", "neumann", 0.0)

def plot_over_line(grid_bucket, line_points, variable="pressure"):
    """
    Plot values over a line in a grid bucket.
    """
    # Project the variable onto the line
    line_matrix = pp.project_line_matrix(grid_bucket, line_points)
    values = line_matrix @ grid_bucket.get_data(variable)
    
    # Extract coordinates along the line
    line_coords = grid_bucket.get_geometry().get_points(line_points)
    
    # Save to CSV
    filename = f"{variable}_line.csv"
    with open(filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['x', 'y', variable])
        for i, coord in enumerate(line_coords):
            writer.writerow([coord[0], coord[1], values[i]])
    
    print(f"Saved {variable} along line to {filename}")

# Set tolerance and mesh size parameters
tolerance = 1e-6
mesh_size = 0.1

# Define domain
domain = pp.Domain([0, 0, 0], [1, 1, 1])

# Import grid bucket from CSV (simulated here with a simple grid)
# In a real scenario, you would load from a CSV file
grid = pp.CartGrid([10, 10], [mesh_size, mesh_size])
grid_bucket = pp.GridBucket(grid)

# Compute geometry, coarsen, and assign node ordering
grid_bucket.compute_geometry()
grid_bucket.coarsen()
grid_bucket.assign_node_ordering()

# Assign parameters using add_data
add_data(grid_bucket, domain)

# Define solver using DualVEMMixDim
solver = pp.DualVEMMixDim()

# Compute matrix and RHS
matrix, rhs = solver.assemble_matrix(grid_bucket), solver.assemble_rhs(grid_bucket)

# Solve the system
solution = np.linalg.solve(matrix, rhs)
grid_bucket.set_data("pressure", solution)

# Split solution, extract discharge and pressure
discharge = pp.discharge(grid_bucket)
grid_bucket.set_data("discharge", discharge)

# Project discharge
projected_discharge = pp.project_discharge(grid_bucket)

# Export grid bucket to VTK
pp._export_vtk_grid(grid_bucket, "grid_bucket.vtk")
pp._export_vtk_2d(grid_bucket, "pressure_2d.vtk", "pressure")
pp._export_vtk_2d(grid_bucket, "discharge_2d.vtk", "discharge")

# Define bounding box and points
bounding_box = pp.bounding_box(grid_bucket)
num_points = 100

# Create points along x and y axes
x_line_points = np.linspace(0, 1, num_points)[:, None]
y_line_points = np.linspace(0, 1, num_points)[:, None]

# Plot pressure along lines
plot_over_line(grid_bucket, x_line_points, "pressure")
plot_over_line(grid_bucket, y_line_points, "pressure")

# Print diameter and number of cells
diameter = np.linalg.norm(bounding_box[1] - bounding_box[0])
num_cells_2d = grid_bucket.num_cells
num_cells_1d = grid_bucket.num_cells_1d

print(f"Diameter of grid bucket: {diameter}")
print(f"Number of cells in 2D: {num_cells_2d}")
print(f"Number of cells in 1D: {num_cells_1d}")