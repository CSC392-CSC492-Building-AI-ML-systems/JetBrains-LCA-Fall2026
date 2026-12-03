import argparse
import sys
import numpy as np
from sirf.STIR import ListmodeToSinograms, AcquisitionData, AcquisitionDataProcessor, show_2D_array, show_3D_array, preprocess_acquisition_data, from_acquisition_data, new_acquisition_data, set_acquisition_data, DataHandleVector, TestSTIRAcquisitionDataAlgebraFile, TestGadgetronAcquisitionDataAlgebra, TestSTIRAcquisitionDataAlgebraMemory, examples_data_path, petmr_data_path, mr_data_path, Acquisition, ImageData

def main():
    parser = argparse.ArgumentParser(description="Convert listmode data to sinograms using SIRF.")
    parser.add_argument("--data-path", type=str, default=examples_data_path, help="Path to data files")
    parser.add_argument("--listmode-file", type=str, required=True, help="Path to listmode file")
    parser.add_argument("--output-prefix", type=str, required=True, help="Output file prefix")
    parser.add_argument("--raw-data-template", type=str, default="raw_data_template", help="Raw data template")
    parser.add_argument("--time-interval", type=float, default=1.0, help="Scanning time interval to convert")
    parser.add_argument("--reconstruction-engine", type=str, default="STIR", choices=["STIR", "Gadgetron"], help="Reconstruction engine")
    parser.add_argument("--acquisition-storage-scheme", type=str, default="STIR", choices=["STIR", "Gadgetron"], help="Acquisition data storage scheme")
    parser.add_argument("--no-interactive", action="store_true", help="Disable interactive mode")
    
    args = parser.parse_args()
    
    try:
        # Set acquisition data storage scheme
        scheme = args.acquisition_storage_scheme
        
        # Read acquisition data template
        if scheme == "STIR":
            template = TestSTIRAcquisitionDataAlgebraFile(args.data_path + "/raw_data_template")
        elif scheme == "Gadgetron":
            template = TestGadgetronAcquisitionDataAlgebra(args.data_path + "/raw_data_template")
        else:
            raise ValueError("Invalid acquisition storage scheme")
        
        # Create listmode-to-sinograms converter object
        converter = ListmodeToSinograms()
        
        # Set input, output and template files
        converter.set_input_file(args.listmode_file)
        converter.set_output_file_prefix(args.output_prefix)
        converter.set_template(template)
        
        # Set time interval
        converter.set_time_interval(args.time_interval)
        
        # Set some flags
        converter.set_reconstruction_engine(args.reconstruction_engine)
        converter.set_interactive_mode(not args.no_interactive)
        
        # Set up the converter
        converter.setup()
        
        # Perform the conversion
        converter.convert()
        
        # Get access to the sinograms
        sinograms = converter.get_sinograms()
        
        # Copy the acquisition data into a Python array
        acquisition_data = sinograms[0]
        array_data = from_acquisition_data(acquisition_data)
        
        # Print the acquisition data dimensions
        print(f"Acquisition data dimensions: {array_data.shape}")
        
        # Optionally show a 2D array of the acquisition data
        if not args.no_interactive:
            show_2D_array(array_data)
        
        # Estimate randoms
        randoms = acquisition_data.estimate_randoms()
        
        # Convert the randoms to an array
        array_randoms = from_acquisition_data(randoms)
        
        # Optionally show a 2D array of the randoms
        if not args.no_interactive:
            show_2D_array(array_randoms)
            
    except Exception as e:
        print(f"An error occurred: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()