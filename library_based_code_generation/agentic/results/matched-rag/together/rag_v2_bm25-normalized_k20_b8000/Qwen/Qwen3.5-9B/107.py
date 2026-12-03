import os
import tempfile
import numpy as np
import porepy as pp

def add_data_to_bucket(bucket, k_factor, apertures, bc_type):
    """
    Add data to a given grid bucket.
    
    Parameters:
    bucket (GridBucket): The grid bucket to add data to.
    k_factor (float): Permeability factor.
    apertures (float): Aperture size.
    bc_type (str): Boundary condition type ('inflow' or 'outflow').
    """
    # Define permeability
    bucket.set_permeability(k_factor)
    
    # Define apertures
    bucket.set_aperture(apertures)
    
    # Define boundary conditions
    if bc_type == 'inflow':
        bucket.set_boundary_condition('left', pp.ConstantBC(1.0))
        bucket.set_boundary_condition('right', pp.ConstantBC(0.0))
    elif bc_type == 'outflow':
        bucket.set_boundary_condition('left', pp.ConstantBC(0.0))
        bucket.set_boundary_condition('right', pp.ConstantBC(1.0))
    
    # Assign coupling permeability for edges
    bucket.set_coupling_permeability(k_factor)

def write_network_to_csv(network_str, filename):
    """
    Write a network of points to a CSV file.
    
    Parameters:
    network_str (str): The network defined as a string.
    filename (str): The name of the CSV file.
    """
    with open(filename, 'w') as f:
        f.write(network_str)

def main(k_factor, description, mesh_size):
    """
    Main function to create a grid bucket, compute geometry, solve equations, and export results.
    
    Parameters:
    k_factor (float): Permeability factor.
    description (str): Description of the scenario.
    mesh_size (float): Mesh size.
    """
    # Create a temporary CSV file for the network
    temp_csv = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv')
    network_str = f"x,y\n0.0,0.0\n{mesh_size},0.0\n{mesh_size},{mesh_size}\n0.0,{mesh_size}\n"
    write_network_to_csv(network_str, temp_csv.name)
    
    # Create a grid bucket from the CSV file
    bucket = pp.GridBucket.from_file(temp_csv.name)
    
    # Compute geometry
    bucket.compute_geometry()
    
    # Optionally generate a coarse grid
    if mesh_size > 0.1:
        bucket.generate_coarse_grid()
    
    # Assign parameters to the grid bucket
    add_data_to_bucket(bucket, k_factor, 0.01, 'inflow')
    
    # Solve a system of equations using the DualVEMMixDim solver
    solver = pp.DualVEMMixDim()
    solver.assemble_in_bucket(bucket)
    solver.solve()
    
    # Extract and project the solution
    solution = solver.get_solution()
    projected_solution = solver.project_solution(solution)
    
    # Export results to a VTK file
    output_file = f"{description}_result.vtk"
    pp.to_vtk(projected_solution, output_file)
    
    # Print out some information about the grid bucket
    print(f"Grid Bucket: {description}")
    print(f"Number of cells: {bucket.n_cells}")
    print(f"Number of nodes: {bucket.n_nodes}")
    
    # Clean up temporary file
    os.remove(temp_csv.name)

def blocking_scenario():
    """
    Function for blocking scenario.
    """
    main(k_factor=1e-12, description='blocking', mesh_size=0.5)

def permeable_scenario():
    """
    Function for permeable scenario.
    """
    main(k_factor=1e-9, description='permeable', mesh_size=0.5)

if __name__ == "__main__":
    blocking_scenario()
    permeable_scenario()