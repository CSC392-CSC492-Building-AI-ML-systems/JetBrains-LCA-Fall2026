import numpy as np
from simpa import *

# Global Parameters
VOLUME_DIMENSIONS = [100, 100, 100]
SPACING = 0.5
WAVELENGTHS = [600, 650, 700, 750, 800]
MU_A = 0.1
MU_S = 1.0
MU_S_PRIME = 0.1

def create_tissue_structure():
    """
    Creates a tissue structure with background, muscle, epidermis, and two blood vessels.
    """
    tissue_library = TissueLibrary()
    
    # Define tissue properties
    background_properties = OpticalTissueProperties()
    background_properties.set_mu_a(MU_A)
    background_properties.set_mu_s(MU_S)
    background_properties.set_mu_s_prime(MU_S_PRIME)
    
    muscle_properties = OpticalTissueProperties()
    muscle_properties.set_mu_a(MU_A * 1.5)
    muscle_properties.set_mu_s(MU_S * 1.2)
    muscle_properties.set_mu_s_prime(MU_S_PRIME * 1.2)
    
    epidermis_properties = OpticalTissueProperties()
    epidermis_properties.set_mu_a(MU_A * 2.0)
    epidermis_properties.set_mu_s(MU_S * 1.5)
    epidermis_properties.set_mu_s_prime(MU_S_PRIME * 1.5)
    
    blood_vessel_properties = OpticalTissueProperties()
    blood_vessel_properties.set_mu_a(MU_A * 5.0)
    blood_vessel_properties.set_mu_s(MU_S * 2.0)
    blood_vessel_properties.set_mu_s_prime(MU_S_PRIME * 2.0)
    
    # Create morphological properties
    morphological_properties = MorphologicalTissueProperties()
    morphological_properties.set_layer_thickness("background", 50)
    morphological_properties.set_layer_thickness("muscle", 30)
    morphological_properties.set_layer_thickness("epidermis", 10)
    
    # Create the tissue structure
    tissue_structure = create_simple_tissue_model(
        volume_dimensions=VOLUME_DIMENSIONS,
        spacing=SPACING,
        tissue_library=tissue_library,
        optical_properties={
            "background": background_properties,
            "muscle": muscle_properties,
            "epidermis": epidermis_properties,
            "blood_vessel": blood_vessel_properties
        },
        morphological_properties=morphological_properties
    )
    
    # Add blood vessels manually as cylinders
    vessel_radius = 2
    vessel_length = 20
    vessel_position_1 = [25, 25, 25]
    vessel_position_2 = [75, 75, 75]
    
    # Helper to create cylinder mask
    def create_cylinder_mask(center, radius, length, volume_dims, spacing):
        x, y, z = np.meshgrid(np.arange(volume_dims[0]), np.arange(volume_dims[1]), np.arange(volume_dims[2]))
        mask = np.zeros(volume_dims, dtype=bool)
        for i in range(volume_dims[0]):
            for j in range(volume_dims[1]):
                for k in range(volume_dims[2]):
                    dist = np.sqrt((i - center[0])**2 + (j - center[1])**2)
                    if dist <= radius:
                        # Check if within length range along z-axis
                        if abs(k - center[2]) <= length / 2:
                            mask[i, j, k] = True
        return mask
    
    # Create vessel masks
    vessel_mask_1 = create_cylinder_mask(vessel_position_1, vessel_radius, vessel_length, VOLUME_DIMENSIONS, SPACING)
    vessel_mask_2 = create_cylinder_mask(vessel_position_2, vessel_radius, vessel_length, VOLUME_DIMENSIONS, SPACING)
    
    # Combine masks
    tissue_structure["blood_vessel"] = vessel_mask_1 | vessel_mask_2
    
    return tissue_structure

def main():
    # Create simulation volume
    simulation_volume = create_simulation_volume(
        volume_dimensions=VOLUME_DIMENSIONS,
        spacing=SPACING
    )
    
    # Create tissue structure
    tissue_structure = create_tissue_structure()
    
    # Run simulation for all wavelengths
    simulation_results = run_simulation(
        simulation_volume=simulation_volume,
        tissue_structure=tissue_structure,
        wavelengths=WAVELENGTHS
    )
    
    # Perform linear unmixing
    unmixing_results = LinearUnmixing(
        simulation_results=simulation_results,
        wavelengths=WAVELENGTHS
    )
    
    # Test reconstruction
    reconstruction_test = test_reconstruction_of_simulation(
        simulation_results=simulation_results,
        unmixing_results=unmixing_results
    )
    
    # Visualize results
    visualization = TestLinearUnmixingVisual(
        simulation_results=simulation_results,
        unmixing_results=unmixing_results,
        wavelengths=WAVELENGTHS
    )
    
    print("Simulation and linear unmixing completed successfully.")
    print(f"Reconstruction test passed: {reconstruction_test}")

if __name__ == "__main__":
    main()