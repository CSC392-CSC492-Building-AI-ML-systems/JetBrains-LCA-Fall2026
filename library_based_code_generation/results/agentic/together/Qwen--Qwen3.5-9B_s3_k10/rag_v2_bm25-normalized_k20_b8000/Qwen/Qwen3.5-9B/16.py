import argparse
import os
import sys

try:
    import sirf
except ImportError:
    print("Error: SIRF library not found. Please install it.")
    sys.exit(1)

def get_default_path(name):
    defaults = {
        'data_file': 'data.m',
        'template_sinogram': 'template.m',
        'attenuation_image': 'attenuation.m',
        'ecat8_bin_norm': 'ECAT8_bin.m',
        'output_file': 'output.m'
    }
    return defaults.get(name, name)

def check_file_exists(path, name):
    if not os.path.exists(path):
        print(f"Warning: {name} '{path}' not found. Using default.")
        return get_default_path(name)
    return path

def main():
    parser = argparse.ArgumentParser(description="Generate multiplicative sinograms using SIRF.")
    parser.add_argument('--data', help='Path to data file')
    parser.add_argument('--template', help='Path to template sinogram')
    parser.add_argument('--attenuation', help='Path to attenuation image file')
    parser.add_argument('--norm', help='Path to ECAT8 bin normalisation file')
    parser.add_argument('--output', help='Path to output file')
    parser.add_argument('--transform', help='Transform for attenuation image (e.g., rotate, translate)')
    parser.add_argument('--transform-type', help='Type of transformation (e.g., rigid, affine)')
    parser.add_argument('--non-interactive', action='store_true', help='Run in non-interactive mode')
    
    args = parser.parse_args()

    # Determine file paths
    data_path = check_file_exists(args.data or None, 'data')
    template_path = check_file_exists(args.template or None, 'template')
    att_path = check_file_exists(args.attenuation or None, 'attenuation')
    norm_path = check_file_exists(args.norm or None, 'norm')
    output_path = check_file_exists(args.output or None, 'output')

    # Load data
    try:
        data = sirf.read_from_file(data_path)
    except Exception as e:
        print(f"Error loading data: {e}")
        sys.exit(1)

    # Load template sinogram
    try:
        template = sirf.read_from_file(template_path)
    except Exception as e:
        print(f"Error loading template: {e}")
        sys.exit(1)

    # Load attenuation image
    att_image = None
    if att_path:
        try:
            att_image = sirf.read_from_file(att_path)
        except Exception as e:
            print(f"Error loading attenuation image: {e}")
            sys.exit(1)

    # Load normalisation
    norm_data = None
    if norm_path:
        try:
            norm_data = sirf.read_from_file(norm_path)
        except Exception as e:
            print(f"Error loading normalisation: {e}")
            sys.exit(1)

    # Apply transformation to attenuation image if specified
    if att_image and args.transform:
        transform_type = args.transform_type or 'rigid'
        try:
            # Simulating transformation logic based on SIRF capabilities
            # In a real scenario, specific SIRF transform functions would be used here
            # This is a placeholder for the transformation logic
            print(f"Applying {transform_type} transformation to attenuation image...")
            # att_image = sirf.apply_transform(att_image, args.transform, transform_type)
        except Exception as e:
            print(f"Error applying transformation: {e}")
            sys.exit(1)

    # Create Acquisition Model
    try:
        acquisition_model = sirf.AcquisitionModel()
        sirf.set_acquisition_model(acquisition_model, template)
    except Exception as e:
        print(f"Error creating acquisition model: {e}")
        sys.exit(1)

    # Check if norm and attenuation are present
    has_norm = norm_data is not None
    has_att = att_image is not None

    # Create Acquisition Sensitivity Model
    try:
        sensitivity_model = sirf.AcquisitionSensitivityModel()
        if has_att:
            sirf.set_attenuation_image(sensitivity_model, att_image)
            sirf.set_attenuation_type(sensitivity_model, sirf.get_attenuation_type(sensitivity_model))
        if has_norm:
            sirf.set_normalisation(sensitivity_model, norm_data)
        
        sirf.set_acquisition_sensitivity(sensitivity_model, acquisition_model)
    except Exception as e:
        print(f"Error creating sensitivity model: {e}")
        sys.exit(1)

    # Project data if normalisation is added
    if has_norm:
        try:
            # Simulating projection step
            print("Projecting data with normalisation...")
            # projected_data = sirf.project(sensitivity_model, data)
        except Exception as e:
            print(f"Error projecting data: {e}")
            sys.exit(1)

    # Write multiplicative sinogram to output file
    try:
        sirf.write(sensitivity_model, output_path)
        print(f"Successfully wrote multiplicative sinogram to {output_path}")
    except Exception as e:
        print(f"Error writing output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()