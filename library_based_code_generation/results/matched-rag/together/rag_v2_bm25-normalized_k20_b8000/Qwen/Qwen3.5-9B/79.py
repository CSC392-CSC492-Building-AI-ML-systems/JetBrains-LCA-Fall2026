import os
import sys

def setup_dd4hep_simulation():
    # Get the path to the XML file
    install_path = os.environ.get('DD4hepExamplesINSTALL')
    if not install_path:
        raise EnvironmentError("Environment variable DD4hepExamplesINSTALL is not set")
    
    xml_path = os.path.join(install_path, 'OpticalSurfaces/compact', 'compact.xml')
    if not os.path.exists(xml_path):
        raise FileNotFoundError(f"XML file not found at {xml_path}")
    
    # Initialize DD4hepSimulation
    sim = DD4hepSimulation()
    
    # Load the detector description
    sim.loadDetectorDescription(xml_path)
    
    # Get the kernel and detector description
    kernel = sim.getKernel()
    det_desc = kernel.getDetectorDescription()
    
    # Import constants from the detector description
    # This is a placeholder for actual constant usage if needed
    # e.g., material = det_desc.getMaterial('MaterialName')
    
    # Configure Geant4 instance
    geant4 = sim.getGeant4()
    
    # Set up UI with macro if provided
    if len(sys.argv) > 1:
        geant4.setUI(sys.argv[1])
    
    # Configure tracking field
    geant4.setTrackingField()
    
    # Configure event actions
    geant4.setEventActions()
    
    # Configure detector construction
    geant4.setDetectorConstruction()
    
    # Configure particle gun
    gun = geant4.getGun()
    gun.setParticle('gamma')
    gun.setEnergy(5.0)  # 5 keV
    gun.setMultiplicity(1)
    
    # Set up tracker named 'MaterialTester'
    # Assuming this involves adding a specific detector component or setting properties
    # For demonstration, we set a property on the detector construction
    det_constr = geant4.getDetectorConstruction()
    det_constr.setOption('MaterialTester', True)
    
    # Set up physics list
    geant4.setPhysicsList('QGSP_BERT')
    
    # Enable detailed hits and particle info
    enableDetailedHitsAndParticleInfo()
    
    # Execute the simulation
    sim.execute()

if __name__ == '__main__':
    setup_dd4hep_simulation()