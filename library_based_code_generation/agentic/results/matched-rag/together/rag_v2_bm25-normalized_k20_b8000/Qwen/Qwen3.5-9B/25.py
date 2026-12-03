import simsopt
import simsopt.coil
import simsopt.spline
import simsopt.optimization
import simsopt.magneticfield
import simsopt.surface
import numpy as np

# Initialize the library
simsopt.init()

# 1. Define the target surface (Boundary Magnetic Surface)
# Using a simple toroidal surface for demonstration
R = 1.0
a = 0.3
target_surface = simsopt.surface.ToroidalSurface(R, a, 100)

# 2. Define the target normal field
# We want a uniform poloidal field B_theta = 1.0 on the surface
target_field = simsopt.magneticfield.MagneticField(target_surface)
target_field.set_normal_field(0.0, 1.0, 0.0)  # (B_r, B_theta, B_phi)

# 3. Define the initial coils
# Create two circular coils initially
coil1 = simsopt.coil.CircularCoil(R + 0.5, 0.0, 0.0, 1.0, 0.0, 0.0)
coil2 = simsopt.coil.CircularCoil(R + 0.5, 0.0, 0.0, 1.0, 0.0, np.pi)
coils = [coil1, coil2]

# 4. Define the objective function terms
def objective_function(coils, target_field, target_surface):
    total_obj = 0.0
    
    # Term 1: Magnetic field error (MSE between generated and target field)
    B = simsopt.magneticfield.MagneticField(target_surface)
    B.add_coil_field(coils)
    B_error = (B.normal_field - target_field.normal_field)**2
    total_obj += np.sum(B_error)
    
    # Term 2: Coil length (penalize long wires)
    for coil in coils:
        total_obj += coil.length()
    
    # Term 3: Coil-to-coil distance (prevent coils from overlapping too much)
    for i in range(len(coils)):
        for j in range(i + 1, len(coils)):
            dist = simsopt.coil.CoilDistance(coils[i], coils[j])
            total_obj += dist**2
    
    # Term 4: Coil-to-surface distance (prevent coils from touching the target surface)
    for coil in coils:
        dist = simsopt.coil.CoilDistance(coil, target_surface)
        total_obj += dist**2
    
    # Term 5: Curvature (penalize sharp bends)
    for coil in coils:
        kappa = coil.kappa()
        total_obj += np.sum(kappa**2)
    
    # Term 6: Mean squared curvature
    for coil in coils:
        kappa = coil.kappa()
        total_obj += np.mean(kappa**2)
    
    return total_obj

# 5. Perform a Taylor test to verify derivatives
print("Running Taylor test...")
test_coil = simsopt.coil.CircularCoil(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
try:
    simsopt.coil.test_coil_coefficient_derivative(test_coil)
    simsopt.coil.test_coil_kappa_derivative(test_coil)
    print("Taylor test passed.")
except Exception as e:
    print(f"Taylor test failed: {e}")

# 6. Run the first optimization
print("Running first optimization...")
opt1 = simsopt.optimization.Optimization()
opt1.set_objective(objective_function, [coils], [target_field, target_surface])
opt1.set_method("L-BFGS-B")
opt1.set_max_iter(100)
opt1.set_tol(1e-6)

result1 = opt1.run()
optimized_coils_1 = result1[0]

# 7. Run the second optimization with reduced penalty for coil length
print("Running second optimization with reduced length penalty...")
def objective_function_reduced(coils, target_field, target_surface):
    total_obj = 0.0
    
    # Magnetic field error
    B = simsopt.magneticfield.MagneticField(target_surface)
    B.add_coil_field(coils)
    B_error = (B.normal_field - target_field.normal_field)**2
    total_obj += np.sum(B_error)
    
    # Reduced coil length penalty (multiplier 0.1)
    for coil in coils:
        total_obj += 0.1 * coil.length()
    
    # Coil-to-coil distance
    for i in range(len(coils)):
        for j in range(i + 1, len(coils)):
            dist = simsopt.coil.CoilDistance(coils[i], coils[j])
            total_obj += dist**2
    
    # Coil-to-surface distance
    for coil in coils:
        dist = simsopt.coil.CoilDistance(coil, target_surface)
        total_obj += dist**2
    
    # Curvature terms
    for coil in coils:
        kappa = coil.kappa()
        total_obj += np.sum(kappa**2)
        total_obj += np.mean(kappa**2)
    
    return total_obj

opt2 = simsopt.optimization.Optimization()
opt2.set_objective(objective_function_reduced, [optimized_coils_1], [target_field, target_surface])
opt2.set_method("L-BFGS-B")
opt2.set_max_iter(200)
opt2.set_tol(1e-8)

result2 = opt2.run()
final_coils = result2[0]

# 8. Save the optimized coil shapes and currents
print("Saving optimized coil shapes and currents...")
output_dir = "coil_optimization_results"
simsopt.io.save_coils(final_coils, output_dir)
print(f"Coils saved to {output_dir}")