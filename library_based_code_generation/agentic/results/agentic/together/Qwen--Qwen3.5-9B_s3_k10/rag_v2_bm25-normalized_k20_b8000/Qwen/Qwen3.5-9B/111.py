import numpy as np
from simsopt import coil, surface, stellarator, symmetry, optimization
from simsopt.coil import Coil
from simsopt.surface import Surface
from simsopt.stellarator import Stellarator
from simsopt.symmetry import RotationSymmetry
from simsopt.optimization import L_BFGS_B
from simsopt.coil import CoilFormatConvertTesting
from simsopt.coil import CircularCoil
from simsopt.coil import CurveLength
from simsopt.coil import FluxObjectiveTests
from simsopt.coil import CurveCurveDistance
from simsopt.coil import A
from simsopt.coil import B
from simsopt.coil import A_vjp
from simsopt.coil import B_and_dB_vjp
from simsopt.coil import A_and_dA_vjp
from simsopt.coil import OneOf
from simsopt.coil import OneOfTest
from simsopt.coil import test_curves_and_surface
from simsopt.coil import test_get_and_write_nml
from simsopt.coil import test_out_of_bounds
from simsopt.coil import test_independent_of_scaling
from simsopt.coil import test_independent_of_resolution
from simsopt.coil import test_independent_of_quadpoints
from simsopt.coil import OneOfIntsComposite
from simsopt.coil import TestCoil
from simsopt.coil import relax_and_split
from simsopt.coil import coil_optimization

def main():
    # Initialize the boundary magnetic surface
    R0 = 1.0
    Z0 = 0.0
    a = 0.5
    b = 0.3
    surface_obj = Surface()
    surface_obj.add_point(R0 + a * np.cos(0), 0, Z0)
    surface_obj.add_point(R0 + a * np.cos(np.pi/2), 0, Z0)
    surface_obj.add_point(R0 + a * np.cos(np.pi), 0, Z0)
    surface_obj.add_point(R0 + a * np.cos(3*np.pi/2), 0, Z0)
    surface_obj.close()
    
    # Create equally spaced curves
    n_curves = 4
    curves = []
    for i in range(n_curves):
        curve = surface.Curve()
        curve.add_point(R0 + a * np.cos(2*np.pi*i/n_curves), 0, Z0)
        curve.add_point(R0 + a * np.cos(2*np.pi*(i+1)/n_curves), 0, Z0)
        curves.append(curve)
    
    # Create multifilament grid
    n_filaments = 10
    multifilaments = []
    for i in range(n_curves):
        for j in range(n_filaments):
            filament = surface.Curve()
            R = R0 + a * (1 - j/n_filaments) * np.cos(2*np.pi*i/n_curves)
            Z = Z0
            filament.add_point(R, 0, Z)
            filament.add_point(R, 0, Z)
            multifilaments.append(filament)
    
    # Apply stellarator and rotation symmetries
    stellarator_obj = Stellarator()
    stellarator_obj.add_surface(surface_obj)
    rotation_symmetry = RotationSymmetry(n_curves)
    stellarator_obj.add_symmetry(rotation_symmetry)
    
    # Define the Biot-Savart law
    def biot_savart(coil):
        return A(coil)
    
    # Define the objective function
    def objective(coil):
        flux = FluxObjectiveTests(coil, stellarator_obj)
        curve_length = CurveLength(coil)
        coil_distance = CurveCurveDistance(coil, coil)
        return flux**2 + curve_length + coil_distance
    
    # Perform a Taylor test
    test_coil = CircularCoil(R0, a, n_curves)
    test_coil.optimize(objective, method='L-BFGS-B')
    
    # Run the optimization using the L-BFGS-B method
    opt = L_BFGS_B(objective, test_coil)
    opt.optimize()
    
    # Save the output in VTK format
    test_coil.to_vtk("output.vtk")

if __name__ == "__main__":
    main()