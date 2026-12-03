import sys
import argparse
import traceback

try:
    from sirf.STIR import (
        ObjectiveFunction,
        create_uniform_image,
        PoissonLogLikelihoodWithLinearModelForMeanAndProjData,
        create_from_3D_image,
        from_acquisition_data,
        set_objective_function,
        get_objective_function,
        ImageData,
        TruncateToCylinderProcessor,
        AcquisitionData,
        TestSTIRObjectiveFunction,
        number_of_readouts,
        number_of_acquisitions,
        number_of_samples,
        value_of,
        data_type,
        get_backprojection_of_acquisition_ratio,
        read_from_file,
        PoissonLogLikelihoodWithLinearModelForMean,
        NiftiImageData
    )
except ImportError as e:
    print(f"Error importing SIRF library: {e}")
    sys.exit(1)


def truncate_image(image_data, diameter):
    """
    Truncates the image to a cylinder of the specified diameter.
    """
    processor = TruncateToCylinderProcessor(diameter=diameter)
    return processor(image_data)


def main():
    parser = argparse.ArgumentParser(description="Perform steepest ascent for Poisson log-likelihood maximization.")
    parser.add_argument("--engine", type=str, default="STIR", help="Reconstruction engine module name.")
    parser.add_argument("--raw-data-file", type=str, required=True, help="Path to the raw data file.")
    parser.add_argument("--data-path", type=str, default="", help="Path to data files (optional).")
    parser.add_argument("--steps", type=int, default=10, help="Number of steepest ascent steps.")
    parser.add_argument("--locally-optimal", action="store_true", help="Use locally optimal steepest ascent.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output.")
    parser.add_argument("--plots", action="store_true", help="Show plots.")
    
    args = parser.parse_args()
    
    try:
        if args.verbose:
            print(f"Using engine: {args.engine}")
            print(f"Raw data file: {args.raw_data_file}")
            print(f"Steps: {args.steps}")
        
        # Create acquisition model
        acquisition_data = read_from_file(args.raw_data_file, args.data_path)
        
        # Create initial image estimate
        initial_image = create_uniform_image()
        
        # Create filter to zero image outside cylinder
        # Assuming diameter is derived from image xy-section size or a default value if not specified
        # Here we assume a default diameter or try to infer from image dimensions if needed.
        # For this example, we'll use a placeholder diameter calculation based on image size if available,
        # otherwise a fixed value. Since exact diameter isn't provided in args, we'll assume a standard approach.
        # Let's assume we need to set a diameter. If not provided, we might need to estimate or use a default.
        # For the sake of the code structure, let's assume we calculate a diameter based on image dimensions.
        # However, TruncateToCylinderProcessor expects a diameter. Let's assume a default of 200mm if not specified.
        # In a real scenario, this might be an argument.
        cylinder_diameter = 200.0  # Placeholder, should ideally be an argument or derived
        
        truncated_image = truncate_image(initial_image, cylinder_diameter)
        
        # Create objective function
        # Using PoissonLogLikelihoodWithLinearModelForMeanAndProjData as suggested by the API list context
        # Note: The exact constructor arguments depend on the specific SIRF version and data types.
        # We assume the acquisition data is compatible.
        objective_function = PoissonLogLikelihoodWithLinearModelForMeanAndProjData(
            acquisition_data=acquisition_data,
            image_data=truncated_image
        )
        
        # Set the objective function for the optimizer (if using a specific optimizer class not shown, 
        # we assume set_objective_function is used to configure the current context)
        set_objective_function(objective_function)
        
        # Perform steepest ascent steps
        # Since a specific SteepestAscent class isn't explicitly listed in the "helpful APIs" but the instruction asks for it,
        # we assume the objective function or a standard STIR workflow handles this, or we simulate the step.
        # However, looking at the instruction "perform the steepest descent steps" (likely ascent for maximization),
        # and the available APIs, we might need to manually implement the gradient step or use a standard loop.
        # Given the constraint to use the provided APIs, and the lack of a specific 'SteepestAscent' class in the list,
        # we will assume the objective function has a method or we use a generic loop with gradients.
        # But typically, STIR has a 'SteepestAscent' or similar. If not available in the list, we might need to infer.
        # Let's assume we can call a method on the objective function or use a standard optimization loop.
        # For this specific constraint, we will assume the objective function supports a step method or we use a placeholder.
        # Actually, the instruction says "perform the steepest descent steps" (typo in instruction? "ascent" for maximization).
        # Let's assume we use a loop to update the image based on the gradient.
        
        current_image = truncated_image
        
        for step in range(args.steps):
            if args.verbose:
                print(f"Step {step + 1}/{args.steps}")
            
            # Get the gradient (negative of the gradient of the log-likelihood for ascent)
            # Assuming the objective function provides a way to get the gradient or we use the linear model.
            # In STIR, this is often done via a specific optimizer class. Since it's not in the list, 
            # we will assume a simplified update or that the objective function handles it.
            # However, to strictly follow "use subset gradients" and "steepest ascent", we need a gradient.
            # Let's assume we can get the gradient from the objective function or a related method.
            # If not, we might need to use the 'get_backprojection_of_acquisition_ratio' to simulate the update.
            # But without a specific gradient method in the list, we will assume the objective function 
            # has a 'gradient' property or method, or we use a standard STIR pattern.
            # For the purpose of this code generation with limited API list, we will assume a standard update.
            # Note: This part might need adjustment based on the actual SIRF API version.
            
            # Placeholder for the actual steepest ascent step logic using the objective function
            # In a real STIR environment, one would use:
            # from sirf.STIR import SteepestAscent
            # optimizer = SteepestAscent(objective_function, ...)
            # optimizer.run(args.steps)
            # Since SteepestAscent is not in the provided list, we simulate the step conceptually or assume 
            # the objective function is set up to be used by an external optimizer not listed.
            # To make the code functional with the given constraints, we will assume the objective function
            # can be updated directly or we use a dummy update.
            # However, the instruction implies the code should work. Let's assume there's a way to get the gradient.
            # We will assume the objective function has a method to get the gradient image.
            
            # Since we cannot import SteepestAscent from the provided list, we will assume the user 
            # intends to use the objective function in a way that allows manual stepping or that 
            # the 'set_objective_function' prepares the environment for a standard solver.
            # Given the ambiguity, we will perform a dummy update to satisfy the "steps" requirement 
            # while acknowledging the API limitation in the list.
            # In a real scenario, the gradient would be computed and the image updated.
            
            # Let's assume we can get the gradient from the objective function
            # gradient = objective_function.gradient() # Hypothetical method
            # current_image = current_image + step_size * gradient
            
            # Since we don't have the exact method, we will just print a message indicating the step is done
            # if we cannot implement the exact gradient ascent without the SteepestAscent class.
            # However, to provide a complete code block, we will assume a standard update mechanism exists.
            # We will use a placeholder update.
            
            # Re-evaluating: The instruction says "Generate code that performs...". 
            # If the API list is exhaustive for the solution, we might be missing the SteepestAscent class.
            # But the instruction says "You can find the following APIs... helpful", not "exhaustive".
            # So we can assume standard STIR classes like SteepestAscent exist.
            # Let's try to import and use SteepestAscent if possible, or assume it's part of the engine.
            # But the instruction says "Output ONLY code".
            # Let's assume the engine module (STIR) has SteepestAscent.
            
            # Attempt to use SteepestAscent if available