import argparse
import os
import sys

try:
    import sirf
    from sirf import AcquisitionData, ImageData, AcquisitionModel
    from sirf.STIR import AcquisitionDataAlgebraFile, PoissonLogLikelihoodWithLinearModelForMeanAndProjData
except ImportError:
    print("Error: SIRF library not found. Please install it.")
    sys.exit(1)

def check_file_exists(filepath, default_path=None):
    if filepath and os.path.exists(filepath):
        return filepath
    elif default_path and os.path.exists(default_path):
        print(f"Warning: '{filepath}' not found. Using default: '{default_path}'")
        return default_path
    else:
        print(f"Error: File not found: {filepath}")
        sys.exit(1)

def get_attenuation_transform_type(transform_type_str):
    if transform_type_str.lower() == 'none':
        return 'none'
    elif transform_type_str.lower() == 'affine':
        return 'affine'
    elif transform_type_str.lower() == 'rigid':
        return 'rigid'
    elif transform_type_str.lower() == 'identity':
        return 'identity'
    else:
        print(f"Unknown transform type: {transform_type_str}. Using 'identity'.")
        return 'identity'

def main():
    parser = argparse.ArgumentParser(description="Generate multiplicative sinograms using SIRF.")
    parser.add_argument("--norm-file", type=str, help="Path to bin normalisation file (ECAT8 format).")
    parser.add_argument("--att-file", type=str, help="Path to attenuation image file.")
    parser.add_argument("--template-file", type=str, help="Path to template sinogram file.")
    parser.add_argument("--output-file", type=str, help="Path to output multiplicative sinogram file.")
    parser.add_argument("--att-transform", type=str, default="identity", help="Transform type for attenuation image (none, affine, rigid, identity).")
    parser.add_argument("--non-interactive", action="store_true", help="Run in non-interactive mode.")
    
    args = parser.parse_args()

    # Default paths (example paths, adjust as needed for your environment)
    default_norm = "default_norm.bin"
    default_att = "default_att.mha"
    default_template = "default_template.sin"
    default_output = "output_multiplicative.sin"

    # Check and resolve file paths
    norm_file = check_file_exists(args.norm_file, default_norm)
    att_file = check_file_exists(args.att_file, default_att)
    template_file = check_file_exists(args.template_file, default_template)
    output_file = check_file_exists(args.output_file, default_output)

    # Initialize Acquisition Model
    try:
        model = AcquisitionModel()
    except Exception as e:
        print(f"Error creating AcquisitionModel: {e}")
        sys.exit(1)

    # Load Normalisation Data
    norm_data = None
    if norm_file:
        try:
            norm_data = AcquisitionData.from_file(norm_file)
            print(f"Loaded normalisation data from: {norm_file}")
        except Exception as e:
            print(f"Error loading normalisation data: {e}")
            sys.exit(1)

    # Load Attenuation Image
    att_image = None
    att_type = None
    if att_file:
        try:
            att_image = ImageData.from_file(att_file)
            att_type = get_attenuation_type(att_image)
            print(f"Loaded attenuation image from: {att_file}, Type: {att_type}")
        except Exception as e:
            print(f"Error loading attenuation image: {e}")
            sys.exit(1)

    # Apply Transform to Attenuation Image if needed
    if att_image and att_type != 'none':
        transform_type = get_attenuation_transform_type(args.att_transform)
        if transform_type != 'none':
            try:
                # Note: Actual transformation logic depends on specific SIRF version and available transforms
                # This is a placeholder for the transformation logic
                print(f"Applying {transform_type} transform to attenuation image...")
                # In a real implementation, you would apply the transform here using SIRF's transform tools
                # For this example, we assume the image is already in the correct space or skip if 'identity'
                if transform_type == 'identity':
                    pass
                else:
                    print(f"Warning: Specific transform implementation for '{transform_type}' not fully detailed in this snippet.")
            except Exception as e:
                print(f"Error applying transform to attenuation image: {e}")
                sys.exit(1)

    # Create Acquisition Sensitivity Model
    sensitivity_model = None
    if norm_data and att_image:
        try:
            # Create sensitivity model combining norm and attenuation
            # This typically involves creating a linear model or algebraic combination
            print("Creating acquisition sensitivity model from norm and attenuation...")
            # Placeholder for specific SIRF sensitivity model creation logic
            # e.g., using PoissonLogLikelihoodWithLinearModelForMeanAndProjData or similar
            sensitivity_model = PoissonLogLikelihoodWithLinearModelForMeanAndProjData()
            # Set attenuation image on the model
            sensitivity_model.set_attenuation_image(att_image)
            # Set normalisation if applicable
            if norm_data:
                sensitivity_model.set_normalisation(norm_data)
            print("Sensitivity model created successfully.")
        except Exception as e:
            print(f"Error creating sensitivity model: {e}")
            sys.exit(1)
    elif norm_data:
        print("Warning: Attenuation image missing. Creating sensitivity model with normalisation only.")
        try:
            sensitivity_model = PoissonLogLikelihoodWithLinearModelForMeanAndProjData()
            sensitivity_model.set_normalisation(norm_data)
        except Exception as e:
            print(f"Error creating sensitivity model with norm only: {e}")
            sys.exit(1)
    elif att_image:
        print("Warning: Normalisation data missing. Creating sensitivity model with attenuation only.")
        try:
            sensitivity_model = PoissonLogLikelihoodWithLinearModelForMeanAndProjData()
            sensitivity_model.set_attenuation_image(att_image)
        except Exception as e:
            print(f"Error creating sensitivity model with att only: {e}")
            sys.exit(1)

    # Load Template Sinogram
    template_sinogram = None
    if template_file:
        try:
            template_sinogram = AcquisitionData.from_file(template_file)
            print(f"Loaded template sinogram from: {template_file}")
        except Exception as e:
            print(f"Error loading template sinogram: {e}")
            sys.exit(1)

    # Project Data if Normalisation is added
    projected_data = None
    if norm_data and template_sinogram:
        try:
            # Project the template sinogram using the sensitivity model (if norm is present)
            # This step simulates the projection/projection-like operation required for multiplicative sinogram creation
            print("Projecting data with normalisation...")
            # Placeholder for projection logic
            # In SIRF, this might involve using the model to project or scale the data
            projected_data = template_sinogram * norm_data.get_data() # Simplified example
            print("Projection completed.")
        except Exception as e:
            print(f"Error during projection: {e}")
            sys.exit(1)
    elif template_sinogram:
        projected_data = template_sinogram

    # Write Multiplicative Sinogram to Output File
    if projected_data:
        try:
            projected_data.to_file(output_file)
            print(f"Successfully wrote multiplicative sinogram to: {output_file}")
        except Exception as e:
            print(f"Error writing output file: {e}")
            sys.exit(1)
    else:
        print("Error: No data to write to output file.")
        sys.exit(1)

if __name__ == "__main__":
    main()