import sys
import os
import numpy as np
import argparse

try:
    import STIR
    from STIR.acquisition import AcquisitionData, AcquisitionDataProcessor, DataHandleVector
    from STIR.acquisition import preprocess_acquisition_data, set_detector_file, set_parameter_file, set_collimator_file
    from STIR.acquisition import TestSTIRAcquisitionDataAlgebraFile
    from STIR.acquisition import read_from_file, set_acquisition_data
    from STIR.acquisition import label_and_name, name_and_parameters
    from STIR.acquisition import PoissonLogLikelihoodWithLinearModelForMeanAndProjData
    from STIR.acquisition import normalise_zero_and_one
    from STIR.acquisition import estimate_randoms, set_randoms
    from STIR.acquisition import from_acquisition_data
    from STIR.acquisition import examples_data_path
    from STIR.sinogram import ListmodeToSinograms
    from STIR.sinogram import new_acquisition_data
    from STIR.sinogram import DataHandleVector as SinogramDataHandleVector
except ImportError:
    print("Error: STIR library not found. Please install STIR to run this script.")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Estimate randoms from list mode file and compare with delayed coincidences.")
    parser.add_argument("--data-path", type=str, help="Path to data files")
    parser.add_argument("--listmode-file", type=str, help="Listmode file path")
    parser.add_argument("--sinogram-prefix", type=str, help="Sinograms file prefix")
    parser.add_argument("--randoms-file", type=str, help="Randoms file path")
    parser.add_argument("--raw-data-template", type=str, help="Raw data template path")
    parser.add_argument("--time-interval", type=float, default=0.0, help="Scanning time interval")
    parser.add_argument("--reconstruction-engine", type=str, default="default", help="Reconstruction engine")
    parser.add_argument("--storage-scheme", type=str, default="default", help="Acquisition data storage scheme")
    parser.add_argument("--non-interactive", action="store_true", help="Run in non-interactive mode")
    
    args = parser.parse_args()
    
    try:
        # Set up the listmode-to-sinograms converter object
        converter = ListmodeToSinograms()
        
        # Set input, output, and template files
        converter.set_listmode_file(args.listmode_file)
        converter.set_sinogram_prefix(args.sinogram_prefix)
        converter.set_raw_data_template(args.raw_data_template)
        
        # Set time interval and flags for storing delayed coincidences
        converter.set_time_interval(args.time_interval)
        converter.set_store_delayed_coincidences(True)
        
        # Process the data
        converter.process()
        
        # Get access to the sinograms
        sinograms = converter.get_sinograms()
        
        # Estimate the randoms from the delayeds via Maximum Likelihood estimation
        estimated_randoms = estimate_randoms(sinograms)
        
        # Write the estimated randoms to a file
        if args.randoms_file:
            estimated_randoms.write_to_file(args.randoms_file)
        
        # Copy the acquisition data into Python arrays
        acquisition_data = from_acquisition_data(sinograms)
        acquisition_array = np.array(acquisition_data)
        
        # Print out the acquisition data dimensions
        print(f"Acquisition data dimensions: {acquisition_array.shape}")
        
        # Print out the total number of delayed coincidences
        total_delayed = acquisition_array.sum()
        print(f"Total number of delayed coincidences: {total_delayed}")
        
        # Print out the estimated randoms
        estimated_randoms_array = np.array(estimated_randoms)
        print(f"Estimated randoms: {estimated_randoms_array.sum()}")
        
        # Print out the max values
        print(f"Max value in acquisition data: {acquisition_array.max()}")
        print(f"Max value in estimated randoms: {estimated_randoms_array.max()}")
        
        # If not in non-interactive mode, display a single sinogram
        if not args.non_interactive:
            sinogram = sinograms[0]
            sinogram_array = np.array(sinogram)
            print("Displaying first sinogram...")
            # Note: Actual display logic depends on the environment (e.g., matplotlib)
            # For this script, we just print the shape and a small snippet
            print(f"Sinogram shape: {sinogram_array.shape}")
            print(f"Sinogram min: {sinogram_array.min()}, max: {sinogram_array.max()}")
            
    except Exception as e:
        print(f"An error occurred during execution: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()