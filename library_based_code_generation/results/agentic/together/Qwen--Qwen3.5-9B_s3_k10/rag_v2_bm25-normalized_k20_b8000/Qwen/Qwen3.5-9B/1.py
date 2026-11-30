import numpy as np
import matplotlib.pyplot as plt
from fealpy import *
from fealpy.mesh import *
from fealpy.function import *
from fealpy.elefun import *
from fealpy.pde import *
from fealpy.quadrule import *
from fealpy.linalg import *
from fealpy.elfi import *
from fealpy.elliptic import *
from fealpy.heat import *

def solve_heat_conduction_adaptive():
    # User parameters
    n_spatial_divisions = 10
    n_temporal_divisions = 5
    error_threshold = 1e-4
    refine_param = 1.0
    coarsen_param = 0.5
    
    # Initialize mesh (unit square)
    mesh = Mesh.init_unit_square([n_spatial_divisions, n_spatial_divisions])
    
    # Define PDE data for heat conduction
    pde_data = HeatConductionPDEData(
        u0 = lambda x: np.sin(np.pi * x[0]) * np.sin(np.pi * x[1]),
        f = lambda x: 0,
        alpha = 1.0,
        kappa = 1.0
    )
    
    # Define finite element space
    fespace = LagrangeFiniteElementSpace(mesh, [2, 2])
    
    # Define boundary conditions
    def boundary_func(x):
        return (x[0] == 0) | (x[0] == 1) | (x[1] == 0) | (x[1] == 1)
    
    bc = Dirichlet(fespace, boundary_func)
    
    # Time stepping parameters
    dt = 1.0 / n_temporal_divisions
    t = 0.0
    
    # Storage for results
    time_steps = []
    errors = []
    mesh_history = []
    
    # Initial solution
    u_old = fespace.zeros()
    u_old.data[:] = pde_data.u0(mesh.nodes)
    
    # Initial error estimate (using recovery)
    def compute_error_estimate(u, pde_data, mesh):
        # Simple L2 error estimate using recovery
        v = fespace.zeros()
        v.data[:] = pde_data.u0(mesh.nodes)
        
        # Compute gradient
        grad_u = fespace.grad(v)
        grad_v = fespace.grad(v)
        
        # Simple residual-based error indicator
        error_indicator = np.sqrt(np.sum(grad_u.data**2))
        return error_indicator
    
    initial_error = compute_error_estimate(u_old, pde_data, mesh)
    print(f"Initial error: {initial_error}")
    
    # Time loop
    for step in range(n_temporal_divisions):
        t_current = t
        
        # Adaptive refinement based on error
        while initial_error > error_threshold:
            # Refine mesh
            mesh = adaptive_refine(mesh, refine_param)
            
            # Update finite element space
            fespace = LagrangeFiniteElementSpace(mesh, [2, 2])
            
            # Re-apply boundary conditions
            bc = Dirichlet(fespace, boundary_func)
            
            # Recompute error estimate
            initial_error = compute_error_estimate(u_old, pde_data, mesh)
            print(f"Time step {step}, Refinement {len(mesh_history)}, Error: {initial_error:.6e}")
            
            # Save mesh plot
            plt.figure(figsize=(10, 5))
            plt.subplot(1, 2, 1)
            mesh.plot()
            plt.title(f"Mesh after refinement - Error: {initial_error:.6e}")
            plt.savefig(f'mesh_refinement_step_{step}_{len(mesh_history)}.png')
            plt.close()
        
        # Save mesh plot before time step
        plt.figure(figsize=(10, 5))
        mesh.plot()
        plt.title(f"Mesh before time step {step+1}")
        plt.savefig(f'mesh_before_step_{step+1}.png')
        plt.close()
        
        # Time stepping (Euler method for simplicity)
        u_new = fespace.zeros()
        
        # Apply boundary conditions
        u_new.data[:] = u_old.data
        
        # Time integration
        for _ in range(int(dt)):
            # Forward Euler
            u_new.data += dt * pde_data.f(mesh.nodes)
        
        # Update solution
        u_old = u_new
        
        # Coarsen mesh
        mesh = adaptive_coarsen(mesh, coarsen_param)
        
        # Update finite element space
        fespace = LagrangeFiniteElementSpace(mesh, [2, 2])
        
        # Re-apply boundary conditions
        bc = Dirichlet(fespace, boundary_func)
        
        # Compute error at this time step
        error = compute_error_estimate(u_old, pde_data, mesh)
        errors.append(error)
        print(f"Time step {step+1}, Error: {error:.6e}")
        
        # Save mesh plot after coarsening
        plt.figure(figsize=(10, 5))
        mesh.plot()
        plt.title(f"Mesh after coarsening - Time step {step+1}, Error: {error:.6e}")
        plt.savefig(f'mesh_after_step_{step+1}.png')
        plt.close()
        
        # Save solution plot at specified time steps
        if (step + 1) % 2 == 0:  # Plot every other step
            plt.figure(figsize=(10, 5))
            plt.subplot(1, 2, 1)
            plt.contourf(mesh, u_old.data, levels=20, cmap='viridis')
            plt.colorbar(label='Temperature')
            plt.title(f'Solution at t={t_current:.2f}')
            plt.savefig(f'solution_step_{step+1}.png')
            plt.close()
        
        t += dt
    
    # Final summary
    print(f"Final error: {errors[-1]:.6e}")
    print(f"Total time steps: {len(errors)}")
    
    # Plot error history
    plt.figure(figsize=(10, 5))
    plt.plot(errors)
    plt.xlabel('Time Step')
    plt.ylabel('Error Estimate')
    plt.title('Error History')
    plt.savefig('error_history.png')
    plt.close()

if __name__ == "__main__":
    solve_heat_conduction_adaptive()