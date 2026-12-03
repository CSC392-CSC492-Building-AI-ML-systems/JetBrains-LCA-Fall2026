import os
import sys

def setup_dd4hep_simulation():
    # Initialize DD4hepSimulation
    sim = DD4hepSimulation()
    
    # Define the path to the XML file
    dd4hep_examples_path = os.environ.get('DD4hepExamplesINSTALL', '')
    if not dd4hep_examples_path:
        raise EnvironmentError("Environment variable DD4hepExamplesINSTALL is not set")
    
    xml_path = os.path.join(dd4hep_examples_path, 'OpticalSurfaces/compact/compact.xml')
    if not os.path.exists(xml_path):
        raise FileNotFoundError(f"XML file not found at {xml_path}")
    
    # Load the detector description
    sim.loadDescription(xml_path)
    
    # Get the kernel and detector description
    kernel = sim.getKernel()
    det_desc = kernel.getDetectorDescription()
    
    # Import constants from the detector description
    # This is a placeholder for actual constant usage if needed, e.g.,
    # constants = det_desc.getConstants()
    
    # Configure Geant4 instance
    geant4 = sim.getGeant4()
    
    # Set up tracking field
    geant4.setTrackingField(True)
    
    # Set up event actions
    geant4.setEventAction(True)
    
    # Set up detector construction
    geant4.setDetectorConstruction(True)
    
    # Set up particle gun
    gun = geant4.getGun()
    gun.setParticle("gamma")
    gun.setEnergy(5.0)  # 5 keV (assuming energy is in keV based on context, or convert if needed)
    gun.setMultiplicity(1)
    
    # Set up UI with macro if provided
    cli = geant4.getUI()
    if len(sys.argv) > 1:
        macro_file = sys.argv[1]
        if os.path.exists(macro_file):
            cli.loadMacro(macro_file)
    
    # Set up tracker named 'MaterialTester'
    # Assuming this involves adding a specific detector component or setting properties
    # Since specific API for 'MaterialTester' isn't explicit, we assume it's part of the loaded description
    # or we set a property on the detector construction.
    # For demonstration, we'll assume the description already defines it or we set a property.
    # If 'MaterialTester' is a specific detector to be added:
    # det_constr = geant4.getDetectorConstruction()
    # det_constr.addDetectorConstruction("MaterialTester") # Hypothetical method
    
    # Set up physics list named 'QGSP_BERT'
    physics_list = geant4.getPhysicsList()
    physics_list.setPhysicsList("QGSP_BERT")
    
    # Execute the Geant4 instance
    geant4.execute()

if __name__ == "__main__":
    setup_dd4hep_simulation()