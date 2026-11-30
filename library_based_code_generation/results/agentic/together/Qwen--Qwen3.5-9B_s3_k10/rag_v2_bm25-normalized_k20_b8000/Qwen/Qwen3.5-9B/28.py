import argparse
import sys
import numpy as np
import os
from sirf.STIR import (
    AcquisitionData,
    ImageData,
    DataHandleVector,
    PoissonLogLikelihoodWithLinearModelForMeanAndProjData,
    TestSTIRObjectiveFunction,
    OSMAPOSLReconstructor,
    get_default_acquisition_model,
    get_default_image_data,
    get_default_prior,
    get_default_filter,
    get_default_objective_function,
    get_default_reconstruction_engine
)

def reconstruct_image(image, objective_function, prior, filter, n_subsets, n_sub_iterations):
    """
    Performs OSMAPOSL reconstruction.
    
    Parameters:
    - image: Initial image estimate (ImageData)
    - objective_function: Objective function (e.g., PoissonLogLikelihood...)
    - prior: Prior image (ImageData)
    - filter: Filter for the prior (e.g., GaussianFilter)
    - n_subsets: Number of subsets
    - n_sub_iterations: Number of sub-iterations per subset
    
    Returns:
    - Reconstructed image (ImageData)
    """
    reconstructor = OSMAPOSLReconstructor(
        objective_function=objective_function,
        prior=prior,
        filter=filter,
        n_subsets=n_subsets,
        n_sub_iterations=n_sub_iterations
    )
    
    try:
        reconstructed_image = reconstructor(image)
        return reconstructed_image
    except Exception as e:
        print(f"Error during reconstruction: {e}")
        raise

def main():
    parser = argparse.ArgumentParser(description="OSMAPOSL Reconstruction using SIRF/STIR")
    parser.add_argument("--raw-data", type=str, required=True, help="Path to the raw data file")
    parser.add_argument("--data-path", type=str, required=True, help="Path to the data files directory")
    parser.add_argument("--n-subsets", type=int, default=4, help="Number of subsets")
    parser.add_argument("--n-sub-iterations", type=int, default=10, help="Number of sub-iterations")
    parser.add_argument("--engine", type=str, default="CUDA", help="Reconstruction engine (e.g., CUDA, CPU)")
    parser.add_argument("--no-plots", action="store_true", help="Disable display of plots")
    
    args = parser.parse_args()
    
    try:
        # Create acquisition model
        acquisition_model = get_default_acquisition_model()
        
        # Load acquisition data
        try:
            acquisition_data = AcquisitionData(args.raw_data)
        except Exception as e:
            print(f"Error loading acquisition data: {e}")
            sys.exit(1)
        
        # Create initial image estimate
        try:
            initial_image = get_default_image_data(acquisition_model)
        except Exception as e:
            print(f"Error creating initial image: {e}")
            sys.exit(1)
        
        # Create prior
        try:
            prior = get_default_prior(acquisition_model)
        except Exception as e:
            print(f"Error creating prior: {e}")
            sys.exit(1)
        
        # Create filter
        try:
            filter_obj = get_default_filter(acquisition_model)
        except Exception as e:
            print(f"Error creating filter: {e}")
            sys.exit(1)
        
        # Create objective function
        try:
            objective_function = get_default_objective_function(acquisition_model)
        except Exception as e:
            print(f"Error creating objective function: {e}")
            sys.exit(1)
        
        # Set reconstruction engine
        try:
            OSMAPOSLReconstructor.set_reconstruction_engine(args.engine)
        except Exception as e:
            print(f"Error setting reconstruction engine: {e}")
            sys.exit(1)
        
        # Perform reconstruction
        try:
            reconstructed_image = reconstruct_image(
                image=initial_image,
                objective_function=objective_function,
                prior=prior,
                filter=filter_obj,
                n_subsets=args.n_subsets,
                n_sub_iterations=args.n_sub_iterations
            )
        except Exception as e:
            print(f"Reconstruction failed: {e}")
            sys.exit(1)
        
        # Display result if plots are enabled
        if not args.no_plots:
            try:
                reconstructed_image.display()
            except Exception as e:
                print(f"Error displaying image: {e}")
        
        print("Reconstruction completed successfully.")
        
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()