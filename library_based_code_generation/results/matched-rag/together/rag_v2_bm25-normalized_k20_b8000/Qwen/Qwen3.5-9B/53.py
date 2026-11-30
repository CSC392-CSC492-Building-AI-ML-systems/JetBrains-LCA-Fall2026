import numpy as np
from simpa import (
    create_simulation_volume,
    run_simulation,
    LinearUnmixing,
    TissueLibrary,
    TissueProperties,
    OpticalTissueProperties,
    MorphologicalTissueProperties,
    create_example_tissue,
    TestLinearUnmixingVisual,
    SimulationModule
)

def create_tissue_structure():
    """
    Creates a tissue structure with background, muscle, epidermis, and two blood vessels.
    """
    # Define global parameters
    volume_dimensions = [100, 100, 100]
    spacing = 0.1
    wavelengths = [650, 800, 1064]  # nm

    # Create simulation volume
    simulation_volume = create_simulation_volume(
        volume_dimensions=volume_dimensions,
        spacing=spacing
    )

    # Define tissue properties
    tissue_library = TissueLibrary()

    # Background (Fat)
    fat_properties = OpticalTissueProperties(
        absorption_coefficient=0.01,
        reduced_scattering_coefficient=0.5,
        anisotropy=0.9
    )
    fat_morphology = MorphologicalTissueProperties(
        volume_fraction=0.8,
        shape="sphere",
        radius=50
    )
    tissue_library.add_tissue("fat", fat_properties, fat_morphology)

    # Muscle Layer
    muscle_properties = OpticalTissueProperties(
        absorption_coefficient=0.02,
        reduced_scattering_coefficient=1.0,
        anisotropy=0.9
    )
    muscle_morphology = MorphologicalTissueProperties(
        volume_fraction=0.1,
        shape="box",
        position=[0, 0, 0],
        size=[100, 100, 50]
    )
    tissue_library.add_tissue("muscle", muscle_properties, muscle_morphology)

    # Epidermis Layer
    epidermis_properties = OpticalTissueProperties(
        absorption_coefficient=0.005,
        reduced_scattering_coefficient=0.3,
        anisotropy=0.95
    )
    epidermis_morphology = MorphologicalTissueProperties(
        volume_fraction=0.05,
        shape="box",
        position=[0, 0, 45],
        size=[100, 100, 10]
    )
    tissue_library.add_tissue("epidermis", epidermis_properties, epidermis_morphology)

    # Blood Vessel 1
    blood1_properties = OpticalTissueProperties(
        absorption_coefficient=0.1,
        reduced_scattering_coefficient=0.8,
        anisotropy=0.9
    )
    blood1_morphology = MorphologicalTissueProperties(
        volume_fraction=0.02,
        shape="cylinder",
        position=[20, 20, 20],
        radius=5,
        length=40
    )
    tissue_library.add_tissue("blood_vessel_1", blood1_properties, blood1_morphology)

    # Blood Vessel 2
    blood2_properties = OpticalTissueProperties(
        absorption_coefficient=0.1,
        reduced_scattering_coefficient=0.8,
        anisotropy=0.9
    )
    blood2_morphology = MorphologicalTissueProperties(
        volume_fraction=0.02,
        shape="cylinder",
        position=[70, 70, 20],
        radius=5,
        length=40
    )
    tissue_library.add_tissue("blood_vessel_2", blood2_properties, blood2_morphology)

    # Create the tissue structure
    tissue_structure = create_example_tissue(
        simulation_volume=simulation_volume,
        tissue_library=tissue_library
    )

    return tissue_structure, wavelengths

def run_simulation_and_unmix(tissue_structure, wavelengths):
    """
    Runs the simulation and performs linear unmixing.
    """
    # Run simulation
    simulation_results = run_simulation(
        simulation_volume=tissue_structure["simulation_volume"],
        tissue_structure=tissue_structure["tissue_structure"],
        wavelengths=wavelengths
    )

    # Perform linear unmixing
    unmixing_results = LinearUnmixing(
        simulation_results=simulation_results,
        tissue_structure=tissue_structure["tissue_structure"]
    )

    return simulation_results, unmixing_results

def visualize_results(simulation_results, unmixing_results):
    """
    Visualizes the simulation and unmixing results.
    """
    # Visualize simulation
    SimulationModule.visualize_simulation(simulation_results)

    # Visualize unmixing
    TestLinearUnmixingVisual.visualize(unmixing_results)

if __name__ == "__main__":
    # Create tissue structure
    tissue_structure, wavelengths = create_tissue_structure()

    # Run simulation and unmixing
    simulation_results, unmixing_results = run_simulation_and_unmix(tissue_structure, wavelengths)

    # Visualize results
    visualize_results(simulation_results, unmixing_results)

    print("Simulation and linear unmixing completed successfully.")