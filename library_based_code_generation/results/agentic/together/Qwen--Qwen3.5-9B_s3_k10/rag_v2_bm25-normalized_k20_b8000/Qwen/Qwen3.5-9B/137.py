import numpy as np
import scipy
import os
import sys
import porepy as pp

# Append a path to the system path (example: adding a custom directory)
sys.path.append('/path/to/custom/modules')

# Import the custom module
try:
    import soultz_grid
except ImportError:
    raise ImportError("The module 'soultz_grid' is required but not found.")

def add_data_darcy(gb, domain, tol):
    """
    Add parameters related to Darcy's law to the grid bucket and domain.
    
    Parameters:
    gb : GridBucket
        The grid bucket to add data to.
    domain : dict
        Dictionary containing domain parameters.
    tol : float
        Tolerance for numerical operations.
    """
    # Example: Set permeability, source, aperture, and boundary conditions
    gb.add_data("permeability", domain.get("permeability", 1e-12))
    gb.add_data("source", domain.get("source", 0.0))
    gb.add_data("aperture", domain.get("aperture", 0.01))
    gb.add_data("bc_type", domain.get("bc_type", "dirichlet"))
    gb.add_data("bc_value", domain.get("bc_value", 0.0))

def add_data_advection(gb, domain, tol):
    """
    Add parameters related to advection to the grid bucket and domain.
    
    Parameters:
    gb : GridBucket
        The grid bucket to add data to.
    domain : dict
        Dictionary containing domain parameters.
    tol : float
        Tolerance for numerical operations.
    """
    # Example: Set source, porosity, discharge, and boundary conditions
    gb.add_data("source", domain.get("source", 0.0))
    gb.add_data("porosity", domain.get("porosity", 0.2))
    gb.add_data("discharge", domain.get("discharge", 1e-5))
    gb.add_data("bc_type", domain.get("bc_type", "dirichlet"))
    gb.add_data("bc_value", domain.get("bc_value", 0.0))

# Set up parameters for creating a grid
domain_params = {
    "length_scale": 1.0,
    "number_of_cells": 10,
    "permeability": 1e-12,
    "source": 0.0,
    "aperture": 0.01,
    "porosity": 0.2,
    "discharge": 1e-5
}

# Create a grid using the soultz_grid module
try:
    g = soultz_grid.create_grid(domain_params)
except Exception as e:
    print(f"Error creating grid: {e}")
    sys.exit(1)

# Compute geometry
g.compute_geometry()

# Coarsen grid if a certain condition is met
if domain_params.get("coarsen", False):
    g.coarsen()

# Assign node ordering
g.assign_node_ordering()

# Solve Darcy problem
solver_darcy = pp.DualVEMMixDim(g)
solver_darcy.set_parameters(g)

# Add parameters to the grid bucket
gb = solver_darcy.grid.boundary_conditions
add_data_darcy(gb, domain_params, 1e-10)

# Compute matrix and right-hand side vector
A, b = solver_darcy.compute_matrix_and_rhs()

# Solve the system of equations
x = np.linalg.solve(A, b)

# Split the solution
x_split = solver_darcy.split_solution(x)

# Extract discharge and pressure
discharge = x_split["discharge"]
pressure = x_split["pressure"]

# Project discharge
discharge_projected = solver_darcy.project_discharge(discharge)

# Compute total flow rate
total_flow_rate = np.sum(discharge_projected)

# Set up parameters for a transport problem
transport_params = {
    "time_step": 1.0,
    "final_time": 10.0,
    "tolerance": 1e-6
}

# Define solvers for advection and mass matrix
solver_advection = pp.SolverMixedDim(g)
solver_mass = pp.InvMassMatrixMixDim(g)

# Add parameters to the grid bucket
add_data_advection(gb, domain_params, transport_params["tolerance"])

# Compute matrices and right-hand side vectors
A_adv, b_adv = solver_advection.compute_matrix_and_rhs()
M = solver_mass.compute_matrix()

# Perform an LU factorization
A_adv_lu = scipy.linalg.lu(A_adv)

# Initialize a solution vector
u = np.zeros_like(discharge)

# Perform a time-stepping loop
t = 0.0
while t < transport_params["final_time"]:
    # Update solution
    u = solver_advection.solve(A_adv_lu, b_adv, u, M, transport_params["time_step"])
    
    # Export at certain time steps
    if t % transport_params["time_step"] == 0:
        pp._export_pvd_gb(u, f"solution_{t:.2f}.pvd")
    
    t += transport_params["time_step"]

# Export the solution in PVD format
pp.write_pvd("final_solution.pvd", u)

# Save production data to a text file
with open("production_data.txt", "w") as f:
    f.write(f"Total Flow Rate: {total_flow_rate}\n")
    f.write(f"Final Time: {transport_params['final_time']}\n")