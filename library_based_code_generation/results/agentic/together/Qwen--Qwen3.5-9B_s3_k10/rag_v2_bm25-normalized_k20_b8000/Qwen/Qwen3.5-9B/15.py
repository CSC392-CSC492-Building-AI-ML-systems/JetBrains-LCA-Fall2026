import argparse
import numpy as np
from fealpy import *
from fealpy.mesh import MeshFactory
from fealpy.functionspace import FirstKindNedelecFiniteElementSpace2d
from fealpy.elefun import CosSinData
from scipy.sparse import issparse
from scipy.sparse.linalg import spsolve

def recover_curl(solution, mesh):
    """
    Recover the curl of the solution using least squares on each cell.
    """
    cells = mesh.cells
    h = mesh.h
    curl_recovered = np.zeros_like(solution)
    
    # Get cell data
    num_cells = number_of_cells(cells)
    num_nodes = number_of_nodes_of_cells(cells)
    
    # Build local least squares system for each cell
    # For Nedelec elements, we approximate curl by fitting a linear field on each cell
    for i in range(num_cells):
        cell = cells[i]
        node_indices = cell['node']
        x = mesh.x[node_indices]
        y = mesh.y[node_indices]
        
        # Extract solution values at nodes
        phi = solution[node_indices]
        
        # Approximate curl components using finite differences or least squares
        # Here we use a simple least squares fit for the curl components
        # curl_u = div(v) -> not directly applicable, we fit curl components directly
        
        # Construct design matrix for linear curl approximation
        # curl = [a + b*y, c - b*x]
        A = np.column_stack([np.ones(len(x)), y, -x])
        
        # Solve least squares: A @ [a, b, c] = phi
        try:
            coeffs, residuals, rank, s = np.linalg.lstsq(A, phi, rcond=None)
            if len(coeffs) == 3:
                a, b, c = coeffs
                # curl_x = a + b*y, curl_y = c - b*x
                curl_x = a + b * y
                curl_y = c - b * x
                curl_recovered[cell['node']] = np.stack([curl_x, curl_y], axis=1)
        except np.linalg.LinAlgError:
            pass
            
    return curl_recovered

def calculate_least_squares_matrix(mesh, cell):
    """
    Calculate the least squares matrix for a given cell.
    """
    nodes = cell['node']
    x = mesh.x[nodes]
    y = mesh.y[nodes]
    
    # Design matrix for linear curl approximation
    A = np.column_stack([np.ones(len(x)), y, -x])
    return A

def main():
    parser = argparse.ArgumentParser(description='Solve time-harmonic equation with adaptive methods')
    parser.add_argument('--degree', type=int, default=1, help='Degree of the first kind Nedelec element')
    parser.add_argument('--h', type=float, default=0.1, help='Initial mesh size')
    parser.add_argument('--max_iter', type=int, default=5, help='Maximum number of adaptive iterations')
    parser.add_argument('--theta', type=float, default=0.5, help='Theta parameter for adaptive iteration')
    args = parser.parse_args()
    
    # Initialize problem data
    data = CosSinData()
    
    # Create 2D box mesh
    mesh = MeshFactory.box([0, 0, 1, 1], h=args.h)
    
    # Remove fourth quadrant (x > 0.5 and y < 0.5)
    # Create mask for cells to keep
    cells_to_keep = []
    for i in range(number_of_cells(mesh.cells)):
        cell = mesh.cells[i]
        node_indices = cell['node']
        x_coords = mesh.x[node_indices]
        y_coords = mesh.y[node_indices]
        # Keep cell if not all nodes are in fourth quadrant
        if not (np.all(x_coords > 0.5) and np.all(y_coords < 0.5)):
            cells_to_keep.append(i)
    
    # Refine mesh to remove fourth quadrant
    mesh = mesh.submesh(cells_to_keep)
    
    # Adaptive loop
    for iteration in range(args.max_iter):
        # Define function space
        fs = FirstKindNedelecFiniteElementSpace2d(mesh, args.degree)
        
        # Apply Dirichlet boundary conditions
        # Zero boundary conditions on all boundaries
        bcs = DirichletBC(fs, 0, mesh.boundary)
        
        # Build stiffness matrix and load vector
        # For time-harmonic equation: curl(curl E) + k^2 E = 0
        # We use a simplified version with k=1
        k = 1.0
        stiffness_matrix = assemble_matrix(fs, bcs, elefun=elefun.curl_curl_solution, k=k)
        mass_matrix = assemble_matrix(fs, bcs, elefun=elefun.mass_matrix, k=k)
        system_matrix = stiffness_matrix + mass_matrix
        
        # Solve system
        # Create initial guess
        x = np.zeros(fs.dof.shape)
        # Use iterative solver or direct solver
        try:
            solution = spsolve(system_matrix, x)
        except:
            # Fallback to iterative solver
            from scipy.sparse.linalg import cg
            solution = cg(system_matrix, x, tol=1e-6)[0]
        
        # Calculate errors
        exact_solution = data.exact_solution(mesh)
        exact_curl = curl_solution(exact_solution, mesh)
        computed_curl = curl_solution(solution, mesh)
        recovered_curl = recover_curl(solution, mesh)
        
        # L2 errors
        error_sol = norm_l2(exact_solution - solution, mesh)
        error_curl = norm_l2(exact_curl - computed_curl, mesh)
        error_recovered = norm_l2(computed_curl - recovered_curl, mesh)
        
        print(f"Iteration {iteration}: L2 error (sol)={error_sol:.6e}, L2 error (curl)={error_curl:.6e}, L2 error (recovered)={error_recovered:.6e}")
        
        # Refine mesh if not last iteration
        if iteration < args.max_iter - 1:
            # Mark cells for refinement based on recovery error
            cell_errors = np.zeros(number_of_cells(mesh.cells))
            for i in range(number_of_cells(mesh.cells)):
                cell = mesh.cells[i]
                node_indices = cell['node']
                curl_vals = computed_curl[node_indices]
                rec_vals = recovered_curl[node_indices]
                cell_errors[i] = np.linalg.norm(curl_vals - rec_vals)
            
            # Mark cells with high error
            threshold = np.percentile(cell_errors, 50)
            cells_to_refine = np.where(cell_errors > threshold)[0]
            
            # Refine mesh
            mesh = mesh.refine(cells_to_refine)
    
    # Plot error rates
    showmultirate(error_sol, error_curl, error_recovered)

if __name__ == '__main__':
    main()