import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from fealpy import *
from fealpy.mesh import *
from fealpy.quadrature import *
from fealpy.assembly import *
from fealpy.dof import *
from fealpy.functionspace import *
from fealpy.elefun import *
from fealpy.meshop import *

def main():
    # Parse command line arguments
    if len(sys.argv) < 4:
        print("Usage: python script.py <max_iterations> <theta> <k>")
        sys.exit(1)
    
    max_iter = int(sys.argv[1])
    theta = float(sys.argv[2])
    k = int(sys.argv[3])
    
    # Initialize a simplified friction problem on a halfedge polygon mesh
    # Create a simple polygon mesh (e.g., a square)
    mesh = PolygonMesh(np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))
    
    # Define function space
    fs = FunctionSpace(mesh, 'P', 1)
    
    # Define trial and test functions
    u = TrialFunction(fs)
    v = TestFunction(fs)
    
    # Define bilinear form (simplified friction model)
    a = inner(grad(u), grad(v)) * dx
    
    # Define linear form (right-hand side)
    L = inner(Constant(1.0), v) * dx
    
    # Assemble matrix and vector
    A = assemble(a)
    b = assemble(L)
    
    # Apply boundary conditions (simplified)
    bc = DirichletBC(fs, 0, 'on_boundary')
    A, b = apply_linf_bc(A, b, bc)
    
    # Solve the problem
    x = scipy.sparse.linalg.spsolve(A, b)
    u_h = Function(fs, x)
    
    # Initialize data storage
    error_data = []
    residual_data = []
    
    # Loop for maximum number of iterations
    for i in range(max_iter):
        # Solve the problem
        x = scipy.sparse.linalg.spsolve(A, b)
        u_h = Function(fs, x)
        
        # Calculate residuals
        residual = assemble(inner(grad(u_h), grad(v)) * dx - inner(Constant(1.0), v) * dx)
        residual_data.append(residual)
        
        # Calculate high order terms (simplified)
        high_order_term = assemble(inner(grad(u_h), grad(u_h)) * dx)
        
        # Save results and error data to a file
        save_data(f'iteration_{i}.txt', {'residual': residual, 'high_order_term': high_order_term})
        error_data.append({'iteration': i, 'residual': residual, 'high_order_term': high_order_term})
        
        # Plot the mesh and save it as an image file
        mesh.plot()
        plt.savefig(f'mesh_iteration_{i}.png')
        plt.close()
        
        # Refine the mesh based on the residuals (if not the last iteration)
        if i < max_iter - 1:
            # Simplified mesh refinement based on residual
            if residual > 1e-6:
                mesh = mesh.refine()
                fs = FunctionSpace(mesh, 'P', 1)
                A = assemble(a)
                b = assemble(L)
                bc = DirichletBC(fs, 0, 'on_boundary')
                A, b = apply_linf_bc(A, b, bc)
    
    # Save the final error data to a file
    save_data('final_error_data.txt', error_data)
    
    # Display a multi-rate plot
    plt.figure()
    plt.plot([d['iteration'] for d in error_data], [d['residual'] for d in error_data], label='Residual')
    plt.plot([d['iteration'] for d in error_data], [d['high_order_term'] for d in error_data], label='High Order Term')
    plt.xlabel('Iteration')
    plt.ylabel('Value')
    plt.legend()
    plt.savefig('multi_rate_plot.png')
    plt.show()

if __name__ == '__main__':
    main()