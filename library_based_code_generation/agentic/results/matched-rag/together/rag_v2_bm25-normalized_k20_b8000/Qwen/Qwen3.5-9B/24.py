import argparse
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse
from fealpy import *
from fealpy.mesh import TriangleMesh, UniformTimeLine
from fealpy.functionspace import LagrangeFiniteElementSpace
from fealpy.form import BilinearForm, MixedBilinearForm, ScalarConvectionIntegrator
from fealpy.assembly import *
from fealpy.evaluator import *
from fealpy.boundary_condition import *
from navier_stokes_mold_2d import PoisuillePDE

def main():
    parser = argparse.ArgumentParser(description="Solve Poiseuille PDE using FEA")
    parser.add_argument("--degree_motion", type=int, default=1, help="Degree of motion finite element space")
    parser.add_argument("--degree_pressure", type=int, default=1, help="Degree of pressure finite element space")
    parser.add_argument("--num_time_divisions", type=int, default=10, help="Number of time divisions")
    parser.add_argument("--end_time", type=float, default=1.0, help="Evolution end time")
    parser.add_argument("--output_dir", type=str, default="./output", help="Output directory")
    parser.add_argument("--steps", type=int, default=100, help="Number of output steps")
    parser.add_argument("--nonlinear_method", type=str, default="newton", help="Non-linearization method")
    
    args = parser.parse_args()
    
    # Define Poiseuille PDE
    pde = PoisuillePDE()
    
    # Create mesh and time line
    mesh = TriangleMesh.from_unit_square()
    tline = UniformTimeLine(0, args.end_time, args.num_time_divisions)
    
    # Define finite element spaces
    Vh_motion = LagrangeFiniteElementSpace(mesh, args.degree_motion)
    Vh_pressure = LagrangeFiniteElementSpace(mesh, args.degree_pressure)
    
    # Calculate global degrees of freedom
    dof_motion = Vh_motion.number_of_dofs()
    dof_pressure = Vh_pressure.number_of_dofs()
    
    # Create mixed bilinear form
    a = MixedBilinearForm([Vh_motion, Vh_pressure])
    
    # Add domain integrators
    a.add_domain_integrator(pde.get_bilinear_form_integrator())
    
    # Assemble forms
    A = a.assemble()
    
    # Calculate mass matrix for motion space
    M_motion = Vh_motion.get_mass_matrix()
    
    # Initialize error matrix
    error_matrix = np.zeros((args.num_time_divisions, 2))
    
    # Initial conditions
    u = Vh_motion.zeros()
    p = Vh_pressure.zeros()
    
    # Time stepping loop
    for t in tline:
        # Advance to next time level
        tline.advance()
        
        # Create new bilinear form for convection
        a_conv = BilinearForm(Vh_motion)
        a_conv.add_domain_integrator(ScalarConvectionIntegrator(pde.get_convection_coefficient(), u))
        
        # Assemble convection matrix
        A_conv = a_conv.assemble()
        
        # Calculate divergence matrix
        div_matrix = Vh_motion.get_divergence_matrix()
        
        # Calculate new matrix M
        M_new = M_motion + args.steps * A_conv
        
        # Calculate source vector
        f = pde.get_source_vector(t)
        
        # Set up boundary conditions
        bc = DirichletBC(Vh_motion, pde.get_boundary_value(), mesh.boundary)
        
        # Solve system
        x = np.zeros(dof_motion)
        solve(M_new, x, f, bc=bc)
        
        # Update motion and pressure functions
        u = Vh_motion.interpolation(x)
        p = Vh_pressure.zeros()
        
        # Calculate errors
        l2_error = pde.calculate_l2_error(u, p)
        max_error = pde.calculate_max_error(u, p)
        error_matrix[tline.current_level] = [l2_error, max_error]
        
        # Advance to next time level
        tline.advance()
    
    # Print sum of absolute values of motion function
    print(np.sum(np.abs(u.function.values)))

if __name__ == "__main__":
    main()