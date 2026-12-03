import numpy as np
import scipy.sparse
import porepy as pp

def add_data(grid_bucket, domain, permeability_factor):
    """
    Adds parameters to the grid bucket such as permeability, source term, 
    apertures, and boundary conditions.
    """
    # Set permeability
    grid_bucket.set_permeability(permeability_factor * domain.get_permeability())
    
    # Set source term (example: zero source)
    grid_bucket.set_source_term(np.zeros(grid_bucket.n_cells))
    
    # Set apertures (example: constant aperture)
    grid_bucket.set_aperture(1e-4)
    
    # Set boundary conditions (example: Dirichlet on left, Neumann on right)
    grid_bucket.set_boundary_conditions(pp.Dirichlet, pp.Neumann)

def write_network(file_name):
    """
    Writes a predefined network string to a file with the given name.
    """
    network_string = "fracture_network_data_placeholder"
    with open(file_name, 'w') as f:
        f.write(network_string)

def main(permeability_factor, description, coarsen_grid, export_results):
    """
    Main function to set up, solve, and optionally export results.
    """
    # Define mesh parameters
    Lx, Ly = 1.0, 1.0
    nx, ny = 10, 10
    
    # Define domain
    domain = pp.Domain([Lx, Ly])
    
    # File name
    file_name = f"network_{description}.txt"
    
    # Write network to file
    write_network(file_name)
    
    # Import a 2D fracture network from the file
    # Note: In a real scenario, this would parse the file. Here we simulate loading.
    fracture_network = pp.FractureNetwork(file_name)
    
    # Compute the geometry of the grid bucket
    grid_bucket = pp.GridBucket(fracture_network)
    grid_bucket.compute_geometry()
    
    # Optionally coarsen the grid bucket
    if coarsen_grid:
        grid_bucket.coarsen()
    
    # Assign an ordering to the nodes of the grid bucket
    grid_bucket.assign_node_ordering()
    
    # Add data to the grid bucket
    add_data(grid_bucket, domain, permeability_factor)
    
    # Define solvers for flow and source
    solver_flow = pp.DarcyAndTransport()
    solver_source = pp.DarcyAndTransport()
    
    # Compute the right-hand side and the matrix of the linear systems
    rhs = solver_flow.compute_rhs(grid_bucket)
    matrix = solver_flow.compute_matrix(grid_bucket)
    
    # Solve the linear systems
    solution = scipy.sparse.linalg.spsolve(matrix, rhs)
    
    # Split the solution
    solution_split = grid_bucket.split_solution(solution)
    
    # Extract the discharge and pressure from the solution
    discharge = solution_split['discharge']
    pressure = solution_split['pressure']
    
    # Project the discharge
    projected_discharge = grid_bucket.project_discharge(discharge)
    
    # Export results if requested
    if export_results:
        _export_vtk_grid(pressure, file_name + "_pressure.vtk")
        _export_vtk_1d(projected_discharge, file_name + "_discharge.vtk")

def test_vem_blocking():
    """
    Calls the main function with a small permeability factor and the description "blocking".
    """
    main(permeability_factor=1e-15, description="blocking", coarsen_grid=False, export_results=False)

def test_vem_permeable():
    """
    Calls the main function with a large permeability factor and the description "permeable".
    """
    main(permeability_factor=1e-12, description="permeable", coarsen_grid=False, export_results=False)

if __name__ == "__main__":
    test_vem_blocking()
    test_vem_permeable()