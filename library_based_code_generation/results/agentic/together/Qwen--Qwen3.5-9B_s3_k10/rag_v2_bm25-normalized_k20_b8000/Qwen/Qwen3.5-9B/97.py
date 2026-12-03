import argparse
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

try:
    import sirf
    from sirf import ScatterEstimator, SingleScatterSimulator
    from sirf import set_detector_file, set_parameter_file, set_collimator_file
    from sirf import read_from_file, set_attenuation_correction_factors
    from sirf import label_and_name, name_and_parameters
    from sirf import TestSTIRAcquisitionDataAlgebraFile
    from sirf import set_working_folder_file_overwrite, set_attenuation_image
    from sirf import process, normalise_zero_and_one
    from sirf import get_attenuation_image, PoissonLogLikelihoodWithLinearModelForMeanAndProjData
    from sirf import set_attenuation_type, get_attenuation_type, estimate_randoms, set_output_prefix
except ImportError:
    print("Error: The SIRF library is not installed. Please install it using 'pip install sirf'.")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Perform scatter estimation in PET imaging using SIRF.")
    parser.add_argument("--raw-data", required=True, help="Path to the raw data file.")
    parser.add_argument("--randoms-data", required=True, help="Path to the randoms data file.")
    parser.add_argument("--attenuation-correction-factors", required=True, help="Path to the attenuation correction factors file.")
    parser.add_argument("--path-to-normalization-and-attenuation-files", required=True, help="Path to the directory containing normalization and attenuation files.")
    parser.add_argument("--normalization-file", required=True, help="Path to the normalization file.")
    parser.add_argument("--attenuation-image-file", required=True, help="Path to the attenuation image file.")
    parser.add_argument("--output-prefix", required=True, help="Output prefix for scatter estimates.")
    parser.add_argument("--non-interactive", action="store_true", help="Run in non-interactive mode without displaying plots.")
    
    args = parser.parse_args()
    
    try:
        # Set working folder and overwrite settings
        set_working_folder_file_overwrite(args.path_to_normalization_and_attenuation_files)
        
        # Set output prefix
        set_output_prefix(args.output_prefix)
        
        # Read raw data
        raw_data = read_from_file(args.raw_data)
        
        # Read randoms data
        randoms_data = read_from_file(args.randoms_data)
        
        # Read attenuation correction factors
        acf_data = read_from_file(args.attenuation_correction_factors)
        
        # Set attenuation correction factors
        set_attenuation_correction_factors(acf_data)
        
        # Set attenuation image
        set_attenuation_image(args.attenuation_image_file)
        
        # Set detector file
        set_detector_file(args.path_to_normalization_and_attenuation_files)
        
        # Set parameter file
        set_parameter_file(args.path_to_normalization_and_attenuation_files)
        
        # Set collimator file
        set_collimator_file(args.path_to_normalization_and_attenuation_files)
        
        # Normalize zero and one
        normalise_zero_and_one(raw_data)
        normalise_zero_and_one(randoms_data)
        
        # Estimate randoms
        estimate_randoms(randoms_data)
        
        # Set attenuation type
        set_attenuation_type("mu")
        
        # Get attenuation type
        attenuation_type = get_attenuation_type()
        
        # Create scatter estimator
        scatter_estimator = ScatterEstimator()
        
        # Perform scatter estimation
        scatter_estimate = scatter_estimator.process(raw_data, randoms_data)
        
        # Print scatter estimate info
        print(f"Scatter estimate computed successfully.")
        print(f"Output prefix: {args.output_prefix}")
        
        if not args.non_interactive:
            # Display scatter estimate
            print("Displaying scatter estimate...")
            scatter_estimate.display()
            
            # Plot sinogram profile
            print("Plotting sinogram profile...")
            sinogram_profile = scatter_estimate.getSinogramProfile()
            plt.figure(figsize=(10, 6))
            plt.plot(sinogram_profile)
            plt.title("Sinogram Profile of Scatter Estimate")
            plt.xlabel("Bin")
            plt.ylabel("Counts")
            plt.grid(True)
            plt.show()
            
    except Exception as e:
        print(f"An error occurred during scatter estimation: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()