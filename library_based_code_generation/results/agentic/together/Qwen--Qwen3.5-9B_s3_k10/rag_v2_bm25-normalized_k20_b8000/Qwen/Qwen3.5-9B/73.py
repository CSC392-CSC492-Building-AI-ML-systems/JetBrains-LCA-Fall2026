import argparse
import sys
import numpy as np
from sirf.STIR import ListmodeToSinograms, AcquisitionData, AcquisitionDataProcessor, show_2D_array, show_3D_array, examples_data_path, petmr_data_path, mr_data_path, Acquisition, ImageData, DataHandleVector

def main():
    parser = argparse.ArgumentParser(description="Convert listmode data to sinograms using SIRF.")
    parser.add_argument("--data_path", type=str, default=examples_data_path, help="Path to data files")
    parser.add_argument("--listmode_file", type=str, required=True, help="Path to listmode file")
    parser.add_argument("--output_prefix", type=str, required=True, help="Output file prefix")
    parser.add_argument("--raw_data_template", type=str, default="raw_data_template", help="Raw data template")
    parser.add_argument("--time_interval", type=float, default=1.0, help="Scanning time interval to convert")
    parser.add_argument("--reconstruction_engine", type=str, default="STIR", help="Reconstruction engine")
    parser.add_argument("--acquisition_storage_scheme", type=str, default="STIR", choices=["STIR", "Gadgetron"], help="Acquisition data storage scheme")
    parser.add_argument("--disable_interactive", action="store_true", help="Disable interactive mode")
    
    args = parser.parse_args()
    
    try:
        # Set acquisition data storage scheme
        scheme = args.acquisition_storage_scheme
        
        # Read the acquisition data template
        # Note: In a real scenario, this might involve loading a specific template file or configuration
        # Here we assume the template is handled by the converter setup based on the scheme
        template = args.raw_data_template
        
        # Create a listmode-to-sinograms converter object
        converter = ListmodeToSinograms()
        
        # Set the input, output and template files
        converter.set_input_file(args.listmode_file)
        converter.set_output_prefix(args.output_prefix)
        converter.set_template(template)
        
        # Set the time interval
        converter.set_time_interval(args.time_interval)
        
        # Set some flags (e.g., reconstruction engine)
        converter.set_reconstruction_engine(args.reconstruction_engine)
        
        # Set up the converter
        converter.setup()
        
        # Perform the conversion
        converter.convert()
        
        # Get access to the sinograms
        sinograms = converter.get_sinograms()
        
        # Copy the acquisition data into a Python array
        if sinograms is not None:
            acquisition_data = sinograms.as_array()
            
            # Print the acquisition data dimensions
            print(f"Acquisition data dimensions: {acquisition_data.shape}")
            
            # Optionally show a 2D array of the acquisition data
            if not args.disable_interactive:
                print("Showing first slice of acquisition data...")
                show_2D_array(acquisition_data[0])
        
        # Estimate randoms
        # Note: This depends on the specific listmode file format and converter capabilities
        # Assuming the converter provides a method or the sinograms contain randoms
        if hasattr(converter, 'get_randoms'):
            randoms = converter.get_randoms()
            if randoms is not None:
                randoms_array = randoms.as_array()
                print(f"Randoms dimensions: {randoms_array.shape}")
                
                # Optionally show a 2D array of the randoms
                if not args.disable_interactive:
                    print("Showing first slice of randoms...")
                    show_2D_array(randoms_array[0])
        else:
            print("Randoms estimation not available or not supported by this converter instance.")
            
    except Exception as e:
        print(f"An error occurred: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()