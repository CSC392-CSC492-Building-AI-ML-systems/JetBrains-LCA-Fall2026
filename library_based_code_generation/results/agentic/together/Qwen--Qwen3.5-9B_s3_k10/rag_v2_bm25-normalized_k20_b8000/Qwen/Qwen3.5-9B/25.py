import simsopt
import simsopt.spline
import simsopt.coil
import simsopt.optimization
import simsopt.magnet
import simsopt.surface
import numpy as np

def main():
    # Initialize the boundary magnetic surface
    surface = simsopt.surface.SplineSurface()
    # Define a simple toroidal surface for demonstration
    surface.add_spline(simsopt.spline.Spline([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0]
    ]))
    surface.set_periodic([True, False, False])
    surface.set_boundary_conditions([0.0, 0.0, 0.0])
    
    # Create initial coils
    coils = []
    for i in range(2):
        coil = simsopt.coil.CircularCoil(
            simsopt.spline.Spline([
                [0.0, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.5, 0.5, 0.0],
                [0.0, 0.5, 0.0]
            ]),
            current=1.0
        )
        coils.append(coil)
    
    # Define individual terms of the objective function
    def magnetic_field_term(coils, surface):
        return simsopt.magnet.MagneticField(coils, surface).norm()
    
    def coil_length_term(coils):
        return sum(coil.length() for coil in coils)
    
    def coil_to_coil_distance_term(coils):
        distances = []
        for i, coil1 in enumerate(coils):
            for j, coil2 in enumerate(coils):
                if i < j:
                    dist = coil1.distance_to(coil2)
                    distances.append(dist)
        return sum(distances)
    
    def coil_to_surface_distance_term(coils, surface):
        distances = []
        for coil in coils:
            dist = coil.distance_to(surface)
            distances.append(dist)
        return sum(distances)
    
    def curvature_term(coils):
        curvatures = []
        for coil in coils:
            kappa = coil.kappa()
            curvatures.append(np.mean(np.abs(kappa)))
        return sum(curvatures)
    
    def mean_squared_curvature_term(coils):
        curvatures = []
        for coil in coils:
            kappa = coil.kappa()
            curvatures.append(np.mean(kappa**2))
        return sum(curvatures)
    
    # Form the total objective function
    def objective_function(coils, surface):
        return (
            magnetic_field_term(coils, surface) +
            0.1 * coil_length_term(coils) +
            0.01 * coil_to_coil_distance_term(coils) +
            0.01 * coil_to_surface_distance_term(coils, surface) +
            0.001 * curvature_term(coils) +
            0.0001 * mean_squared_curvature_term(coils)
        )
    
    # Perform a Taylor test
    print("Performing Taylor test...")
    test_coil = simsopt.coil.CircularCoil(
        simsopt.spline.Spline([
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.0]
        ]),
        current=1.0
    )
    simsopt.coil.test_coil_coefficient_derivative(test_coil)
    simsopt.coil.test_coil_kappa_derivative(test_coil)
    print("Taylor test completed.")
    
    # Run the optimization
    print("Running first optimization...")
    opt = simsopt.optimization.Optimization()
    opt.set_objective(objective_function)
    opt.set_variables(coils)
    opt.set_surface(surface)
    opt.run()
    
    # Use the result as the initial guess for a subsequent optimization with reduced penalty for coil length
    print("Running second optimization with reduced coil length penalty...")
    coils_optimized = opt.get_variables()
    
    def objective_function_reduced(coils, surface):
        return (
            magnetic_field_term(coils, surface) +
            0.01 * coil_length_term(coils) +  # Reduced penalty
            0.01 * coil_to_coil_distance_term(coils) +
            0.01 * coil_to_surface_distance_term(coils, surface) +
            0.001 * curvature_term(coils) +
            0.0001 * mean_squared_curvature_term(coils)
        )
    
    opt2 = simsopt.optimization.Optimization()
    opt2.set_objective(objective_function_reduced)
    opt2.set_variables(coils_optimized)
    opt2.set_surface(surface)
    opt2.run()
    
    # Save the optimized coil shapes and currents
    print("Saving optimized coil shapes and currents...")
    for i, coil in enumerate(opt2.get_variables()):
        filename = f"coil_{i}.npy"
        np.save(filename, coil.get_spline().get_points())
        print(f"Saved coil {i} to {filename}")

if __name__ == "__main__":
    main()