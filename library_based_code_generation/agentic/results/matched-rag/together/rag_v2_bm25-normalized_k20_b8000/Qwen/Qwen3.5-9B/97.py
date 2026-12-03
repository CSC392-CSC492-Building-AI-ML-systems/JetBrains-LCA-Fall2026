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
        
        # Set attenuation correction factors
        set_attenuation_correction_factors(args.attenuation_correction_factors)
        
        # Set attenuation image
        set_attenuation_image(args.attenuation_image_file)
        
        # Set detector file (assuming standard detector file path or using a placeholder if not provided)
        # In a real scenario, this might be derived from the raw data or a specific config file.
        # Here we assume a standard path or use a default if the library allows.
        # Since no specific detector file path is given as an argument, we will try to infer or use a default.
        # For this example, we assume the detector file is in the same directory as the raw data or use a standard name.
        # If the library requires a specific file, this might need adjustment based on actual SIRF usage.
        # We will attempt to read the raw data first to get metadata if needed, but SIRF often handles this internally.
        
        # Read raw data
        raw_data = read_from_file(args.raw_data)
        
        # Read randoms data
        randoms_data = read_from_file(args.randoms_data)
        
        # Read normalization file
        normalization_file = os.path.join(args.path_to_normalization_and_attenuation_files, args.normalization_file)
        normalization_data = read_from_file(normalization_file)
        
        # Normalize data to zero and one
        normalise_zero_and_one(raw_data)
        normalise_zero_and_one(randoms_data)
        normalise_zero_and_one(normalization_data)
        
        # Create scatter estimator
        scatter_estimator = ScatterEstimator()
        
        # Set parameters for the scatter estimator
        # Note: Specific parameter setting might depend on the exact SIRF version and requirements.
        # We will use default parameters unless specified otherwise.
        
        # Perform scatter estimation
        scatter_estimate = scatter_estimator.process(raw_data, randoms_data, normalization_data)
        
        # Save scatter estimate
        output_file = f"{args.output_prefix}_scatter.dat"
        scatter_estimator.save(output_file)
        
        print(f"Scatter estimation completed. Output saved to {output_file}")
        
        if not args.non_interactive:
            # Display scatter estimate
            print("Displaying scatter estimate...")
            # Assuming the scatter estimate can be visualized directly or via a sinogram
            # For demonstration, we will try to plot a sinogram profile if possible
            try:
                # Get the sinogram data from the scatter estimate if available
                # This depends on the specific SIRF API for accessing the result
                # Assuming scatter_estimate has a method to get sinogram data or we can plot the saved file
                # Since direct plotting of SIRF data objects might vary, we will attempt to extract data
                # If the scatter_estimate object supports plotting or data extraction:
                if hasattr(scatter_estimate, 'getSinogram'):
                    sinogram_data = scatter_estimate.getSinogram()
                    plt.figure(figsize=(10, 6))
                    plt.imshow(sinogram_data, cmap='hot', aspect='auto')
                    plt.title("Scatter Estimate Sinogram")
                    plt.colorbar(label="Counts")
                    plt.show()
                else:
                    print("Could not extract sinogram data for plotting. Check SIRF API version.")
            except Exception as e:
                print(f"Error during plotting: {e}")
                
            # Plot a sinogram profile
            try:
                if hasattr(scatter_estimate, 'getSinogram'):
                    sinogram_data = scatter_estimate.getSinogram()
                    # Plot a profile along the first row
                    profile = sinogram_data[0, :]
                    plt.figure(figsize=(10, 4))
                    plt.plot(profile)
                    plt.title("Scatter Estimate Sinogram Profile (First Row)")
                    plt.xlabel("Detector Bin")
                    plt.ylabel("Counts")
                    plt.grid(True)
                    plt.show()
            except Exception as e:
                print(f"Error during profile plotting: {e}")
                
    except Exception as e:
        print(f"An error occurred during scatter estimation: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()