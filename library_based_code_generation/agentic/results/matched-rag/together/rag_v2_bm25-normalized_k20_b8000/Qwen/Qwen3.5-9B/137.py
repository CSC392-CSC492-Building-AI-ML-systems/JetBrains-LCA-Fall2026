import numpy as np
import scipy.sparse
import os
import sys

# Append a path to the system path
sys.path.append('/path/to/soultz_grid')

# Import necessary modules
try:
    import porepy as pp
    from soultz_grid import create_soultz_grid
except ImportError:
    raise ImportError("Required libraries (porepy, soultz_grid) not found. Please install them.")

def add_data_darcy(gb, domain, tol):
    """
    Add parameters related to Darcy's law to the grid bucket and domain.
    
    Parameters:
    gb : GridBucket
        The grid bucket to add data to.
    domain : dict
        The domain dictionary containing physical parameters.
    tol : float
        Tolerance for numerical operations.
    """
    gb.add("permeability", domain["permeability"])
    gb.add("source", domain["source"])
    gb.add("aperture", domain["aperture"])
    gb.add("bc_type", domain["bc_type"])
    gb.add("tol", tol)

def add_data_advection(gb, domain, tol):
    """
    Add parameters related to advection to the grid bucket and domain.
    
    Parameters:
    gb : GridBucket
        The grid bucket to add data to.
    domain : dict
        The domain dictionary containing physical parameters.
    tol : float
        Tolerance for numerical operations.
    """
    gb.add("source", domain["source"])
    gb.add("porosity", domain["porosity"])
    gb.add("discharge", domain["discharge"])
    gb.add("bc_type", domain["bc_type"])
    gb.add("tol", tol)

# Set up parameters for creating a grid
domain = {
    "permeability": 1e-12,
    "source": 0.0,
    "aperture": 0.01,
    "bc_type": "dirichlet",
    "porosity": 0.2,
    "discharge": 1e-6,
    "tol": 1e-10
}

# Create a grid using the soultz_grid module
try:
    g = create_soultz_grid(domain)
except Exception as e:
    print(f"Error creating grid: {e}")
    sys.exit(1)

# Compute geometry
g.compute_geometry()

# Coarsen grid if a certain condition is met
if g.n_cells > 10000:
    g.coarsen()

# Assign node ordering
g.assign_node_ordering()

# Solve Darcy problem
solver = pp.DualVEMMixDim()
solver.initialize(g)

# Add parameters to grid bucket
gb = solver.grid.boundary
add_data_darcy(gb, domain, domain["tol"])

# Compute matrix and right-hand side vector
A, b = solver.compute_matrix_and_rhs()

# Solve system of equations
x = scipy.sparse.linalg.spsolve(A, b)

# Split solution
x_split = solver.split_solution(x)

# Extract discharge and pressure
discharge = x_split["discharge"]
pressure = x_split["pressure"]

# Project discharge
discharge_proj = solver.project_discharge(discharge)

# Compute total flow rate
total_flow_rate = np.sum(discharge_proj)

# Set up parameters for transport problem
transport_domain = {
    "source": domain["source"],
    "porosity": domain["porosity"],
    "discharge": domain["discharge"],
    "bc_type": domain["bc_type"],
    "tol": domain["tol"]
}

# Define solvers for advection and mass matrix
advect_solver = pp.Advection()
mass_matrix_solver = pp.MassMatrix()

# Initialize solvers
advect_solver.initialize(g)
mass_matrix_solver.initialize(g)

# Add parameters to grid bucket
gb = solver.grid.boundary
add_data_advection(gb, transport_domain, transport_domain["tol"])

# Compute matrices and right-hand side vectors
A_adv, b_adv = advect_solver.compute_matrix_and_rhs()
A_mass, b_mass = mass_matrix_solver.compute_matrix_and_rhs()

# Perform LU factorization
lu_factorization = scipy.sparse.linalg.splu(A_adv)

# Initialize solution vector
u = np.zeros(g.n_cells)

# Time-stepping loop
dt = 1.0
t_end = 10.0
n_steps = int(t_end / dt)

for i in range(n_steps):
    # Update solution
    u = lu_factorization.solve(b_adv + A_mass @ u)
    
    # Export at certain time steps
    if (i + 1) % int(n_steps / 5) == 0:
        solver.export_solution(u, f"solution_step_{i+1}.pvd")

# Export solution in PVD format
solver.export_solution(u, "final_solution.pvd")

# Save production data to a text file
with open("production_data.txt", "w") as f:
    f.write(f"Total Flow Rate: {total_flow_rate}\n")
    f.write(f"Final Time: {t_end}\n")
    f.write(f"Number of Steps: {n_steps}\n")