import porepy as pp
import numpy as np
import os

def add_data_darcy(gb, domain, tol):
    """
    Add data related to Darcy's law to the grid bucket and domain.
    
    Parameters:
    gb (GridBucket): The grid bucket to add data to.
    domain (Domain): The domain object.
    tol (float): Tolerance for numerical operations.
    """
    # Add permeability
    gb.add("permeability", domain.get_permeability())
    
    # Add source term
    gb.add("source", domain.get_source())
    
    # Add aperture
    gb.add("aperture", domain.get_aperture())
    
    # Add boundary conditions
    gb.add("bc", domain.get_boundary_conditions())

def add_data_advection(gb, domain, tol):
    """
    Add data related to advection to the grid bucket and domain.
    
    Parameters:
    gb (GridBucket): The grid bucket to add data to.
    domain (Domain): The domain object.
    tol (float): Tolerance for numerical operations.
    """
    # Add source term
    gb.add("source", domain.get_source())
    
    # Add porosity
    gb.add("porosity", domain.get_porosity())
    
    # Add discharge
    gb.add("discharge", domain.get_discharge())
    
    # Add boundary conditions
    gb.add("bc", domain.get_boundary_conditions())

# Define variables
tol = 1e-6
export_folder = "results"
time = 0.0
n_time_steps = 100
dt = 0.01
export_freq = 10
coarsening = False

# Define mesh size and domain boundaries
mesh_size = {"x": 1.0, "y": 1.0}
domain_boundaries = {"left": 0.0, "right": 1.0, "bottom": 0.0, "top": 1.0}

# Import grid from CSV file
grid_file = "grid.csv"
if os.path.exists(grid_file):
    g = pp.Grid.from_file(grid_file)
else:
    # Create a simple grid if file doesn't exist for demonstration
    g = pp.Grid(2, [0, 0], [1, 1])

# Compute geometry
g.compute_geometry()

# Coarsen grid if necessary
if coarsening:
    g = pp.coarsen(g, tol)

# Assign node ordering
g.assign_node_ordering()

# Create Darcy solver
darcy_solver = pp.DarcySolver()

# Add Darcy data to grid bucket
gb = pp.GridBucket(g)
add_data_darcy(gb, darcy_solver.domain, tol)

# Solve Darcy problem
darcy_solver.solve(gb)

# Extract and project discharge and pressure
discharge = darcy_solver.project_discharge(gb)
pressure = darcy_solver.project_pressure(gb)

# Compute total flow rate
total_flow = np.sum(discharge)

# Export results to VTK file
pp.to_vtk(g, {"pressure": pressure, "discharge": discharge}, os.path.join(export_folder, "darcy_results.vtk"))

# Define physics for advection
physics = pp.Advection()

# Create advection and mass matrix solvers
advection_solver = pp.AdvectionSolver()
mass_matrix_solver = pp.MassMatrixSolver()

# Add advection data to grid bucket
add_data_advection(gb, physics.domain, tol)

# Add time step property to grid bucket
gb.add("time_step", dt)

# Create matrices and right-hand sides
advection_matrix = advection_solver.create_matrix(gb)
advection_rhs = advection_solver.create_rhs(gb)
mass_matrix = mass_matrix_solver.create_matrix(gb)
mass_rhs = mass_matrix_solver.create_rhs(gb)

# Perform LU factorization
advection_solver.lu_factorize(advection_matrix)
mass_matrix_solver.lu_factorize(mass_matrix)

# Initialize solution vector and arrays
solution = np.zeros(gb.n_nodes)
times = []
production = []

# Loop over time steps
for i in range(n_time_steps):
    # Update solution
    advection_solver.solve(advection_matrix, advection_rhs, solution)
    
    # Compute production
    production_rate = np.sum(solution * physics.domain.get_source())
    production.append(production_rate)
    
    # Export solution to VTK file every specified number of time steps
    if (i + 1) % export_freq == 0:
        pp.to_vtk(g, {"concentration": solution}, os.path.join(export_folder, f"advection_step_{i+1}.vtk"))
    
    # Update time
    time += dt
    times.append(time)

# Export time steps to PVD file
pp.to_pvd(os.path.join(export_folder, "advection_simulation.pvd"), times, [f"advection_step_{i+1}.vtk" for i in range(0, n_time_steps, export_freq)])

# Save times and absolute production values to text file
with open(os.path.join(export_folder, "simulation_data.txt"), "w") as f:
    f.write("Time,Production\n")
    for t, p in zip(times, production):
        f.write(f"{t},{abs(p)}\n")