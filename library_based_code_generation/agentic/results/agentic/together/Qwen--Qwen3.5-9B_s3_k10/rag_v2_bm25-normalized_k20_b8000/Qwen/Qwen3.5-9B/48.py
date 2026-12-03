import sys
import argparse
import numpy as np
from STIR import ListmodeToSinograms, AcquisitionData, AcquisitionDataProcessor, DataHandleVector, new_acquisition_data, read_from_file, set_acquisition_data, preprocess_acquisition_data, set_detector_file, set_parameter_file, set_collimator_file, examples_data_path, label_and_name, name_and_parameters, PoissonLogLikelihoodWithLinearModelForMeanAndProjData, normalise_zero_and_one, estimate_randoms, from_acquisition_data, set_randoms, TestSTIRAcquisitionDataAlgebraFile

def main():
    parser = argparse.ArgumentParser(description="Estimate randoms from list mode file and compare with delayed coincidences.")
    parser.add_argument("--data-path", type=str, help="Path to data files")
    parser.add_argument("--listmode-file", type=str, help="Listmode file path")
    parser.add_argument("--sinogram-prefix", type=str, help="Sinograms file prefix")
    parser.add_argument("--randoms-file", type=str, help="Randoms file path")
    parser.add_argument("--raw-data-template", type=str, help="Raw data template path")
    parser.add_argument("--time-interval", type=float, help="Scanning time interval")
    parser.add_argument("--reconstruction-engine", type=str, help="Reconstruction engine")
    parser.add_argument("--storage-scheme", type=str, help="Acquisition data storage scheme")
    parser.add_argument("--non-interactive", action="store_true", help="Run in non-interactive mode")
    
    args = parser.parse_args()
    
    try:
        # Set up paths and parameters
        data_path = args.data_path if args.data_path else examples_data_path
        listmode_file = args.listmode_file
        sinogram_prefix = args.sinogram_prefix
        randoms_file = args.randoms_file
        raw_data_template = args.raw_data_template
        time_interval = args.time_interval
        reconstruction_engine = args.reconstruction_engine
        storage_scheme = args.storage_scheme
        non_interactive = args.non_interactive
        
        # Create ListmodeToSinograms object
        converter = ListmodeToSinograms()
        
        # Set input and output files
        converter.set_listmode_file(listmode_file)
        converter.set_sinogram_prefix(sinogram_prefix)
        converter.set_raw_data_template(raw_data_template)
        
        # Set time interval and flags for delayed coincidences
        converter.set_time_interval(time_interval)
        converter.set_store_delayed_coincidences(True)
        
        # Process the data
        converter.process()
        
        # Get access to sinograms
        sinograms = converter.get_sinograms()
        
        # Get acquisition data
        acq_data = converter.get_acquisition_data()
        
        # Estimate randoms from delayed coincidences via Maximum Likelihood estimation
        estimated_randoms = estimate_randoms(acq_data)
        
        # Write estimated randoms to file
        if randoms_file:
            estimated_randoms.write_to_file(randoms_file)
        
        # Copy acquisition data into Python arrays
        acq_data_array = from_acquisition_data(acq_data)
        
        # Print acquisition data dimensions
        print(f"Acquisition data dimensions: {acq_data_array.shape}")
        
        # Print total number of delayed coincidences
        delayed_count = acq_data.get_number_of_delayed_coincidences()
        print(f"Total number of delayed coincidences: {delayed_count}")
        
        # Print total number of estimated randoms
        randoms_count = estimated_randoms.get_number_of_randoms()
        print(f"Total number of estimated randoms: {randoms_count}")
        
        # Print max values
        print(f"Max value in acquisition data: {np.max(acq_data_array)}")
        print(f"Max value in estimated randoms: {np.max(estimated_randoms)}")
        
        # Display a single sinogram if not in non-interactive mode
        if not non_interactive:
            sinogram = sinograms[0]
            sinogram_array = from_acquisition_data(sinogram)
            print("Displaying first sinogram...")
            # Note: Actual display logic depends on the environment (e.g., matplotlib)
            # For this code, we just print the shape
            print(f"First sinogram shape: {sinogram_array.shape}")
            
    except Exception as e:
        print(f"An error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()