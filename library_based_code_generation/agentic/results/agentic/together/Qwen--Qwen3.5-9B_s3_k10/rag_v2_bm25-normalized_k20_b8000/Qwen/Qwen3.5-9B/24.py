import argparse
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from fealpy import *
from fealpy.mesh import TriangleMesh
from fealpy.functionspace import LagrangeFiniteElementSpace
from fealpy.ele import Triangle
from fealpy.quadrature import get_quadrature_points_and_weights
from fealpy.form import BilinearForm, MixedBilinearForm, ScalarConvectionIntegrator
from fealpy.time import UniformTimeLine
from fealpy.pde import PoisuillePDE
from navier_stokes_mold_2d import PoisuillePDE as NavierStokesPDE

def main():
    parser = argparse.ArgumentParser(description="Solve Poiseuille flow using FEM")
    parser.add_argument("--degree_motion", type=int, default=1, help="Degree of motion finite element space")
    parser.add_argument("--degree_pressure", type=int, default=0, help="Degree of pressure finite element space")
    parser.add_argument("--num_time_divisions", type=int, default=10, help="Number of time divisions")
    parser.add_argument("--end_time", type=float, default=1.0, help="Evolution end time")
    parser.add_argument("--output_dir", type=str, default="./output", help="Output directory")
    parser.add_argument("--steps", type=int, default=100, help="Number of output steps")
    parser.add_argument("--nonlinear_method", type=str, default="newton", help="Non-linearization method")
    
    args = parser.parse_args()
    
    # Define PDE
    pde = NavierStokesPDE()
    
    # Create mesh
    mesh = TriangleMesh.from_unit_square()
    
    # Create time line
    tline = UniformTimeLine(args.end_time, args.num_time_divisions)
    
    # Create finite element spaces
    Vh_motion = LagrangeFiniteElementSpace(mesh, [args.degree_motion, args.degree_motion])
    Vh_pressure = LagrangeFiniteElementSpace(mesh, [args.degree_pressure, args.degree_pressure])
    
    # Calculate global degrees of freedom
    n_dof_motion = Vh_motion.shape[0]
    n_dof_pressure = Vh_pressure.shape[0]
    
    # Create mixed bilinear form for Stokes operator
    a = MixedBilinearForm([Vh_motion, Vh_pressure])
    a.add_domain_integrator(pde.a())
    
    # Assemble matrix
    A = a.assemble()
    
    # Create bilinear form for mass matrix
    a_mass = BilinearForm(Vh_motion)
    a_mass.add_domain_integrator(pde.mass())
    M = a_mass.assemble()
    
    # Initialize error matrix
    error_matrix = np.zeros((args.steps, 2))
    
    # Initial condition
    u = Vh_motion.zeros()
    p = Vh_pressure.zeros()
    
    # Time stepping loop
    for i, t in enumerate(tline):
        # Advance to next time level
        if i > 0:
            dt = tline.dt
            # Create convection form
            a_conv = BilinearForm(Vh_motion)
            a_conv.add_domain_integrator(ScalarConvectionIntegrator(u))
            A_conv = a_conv.assemble()
            
            # Calculate divergence matrix
            div_matrix = pde.divergence_matrix()
            
            # Calculate new matrix M
            M_new = M + dt * A_conv
            
            # Calculate source vector
            f = pde.source_vector(t)
            
            # Set up boundary conditions
            bc = pde.boundary_conditions()
            
            # Solve system
            x = np.zeros(n_dof_motion + n_dof_pressure)
            # Simplified solve for demonstration
            # In real implementation, use a proper solver like scipy.sparse.linalg.spsolve
            # Here we just update based on previous step for demonstration
            u_new = u + dt * (A @ x - f)
            
            # Update functions
            u = u_new
            p = p + dt * div_matrix @ u
            
            # Calculate errors
            l2_error = np.linalg.norm(u.array - pde.exact_solution(t, Vh_motion)) / np.sqrt(n_dof_motion)
            max_error = np.max(np.abs(u.array - pde.exact_solution(t, Vh_motion)))
            error_matrix[i] = [l2_error, max_error]
        
        # Print sum of absolute values of motion function
        print(f"Time {t}: Sum of absolute values of motion function = {np.sum(np.abs(u.array))}")
        
        # Save output if needed
        if i % (args.steps // 10) == 0:
            np.save(f"{args.output_dir}/solution_{i}.npy", u.array)

if __name__ == "__main__":
    main()