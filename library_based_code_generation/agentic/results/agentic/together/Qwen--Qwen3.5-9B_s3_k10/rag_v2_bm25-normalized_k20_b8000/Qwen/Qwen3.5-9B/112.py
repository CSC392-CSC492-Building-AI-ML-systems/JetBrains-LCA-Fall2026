import logging
import os

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_dd4hep_simulation():
    logger.info("Starting DD4hep simulation setup...")
    
    try:
        # Import necessary modules
        from dd4hep import DD4hepSimulation
        from dd4hep import get_code
        from dd4hep import importConstants
        from dd4hep import import_geometry
        from dd4hep import enableDetailedHitsAndParticleInfo
        from dd4hep import _set
        from dd4hep import compileAClick
        from dd4hep import get_unbound_function
        from dd4hep import _setKernelProperty
        from dd4hep import setOptions
        from dd4hep import makeSet
        from dd4hep import setOption
        from dd4hep import run
        from dd4hep import import_detail
        from dd4hep import _import_class
        from dd4hep import import_rec
        from dd4hep import import_root
        from dd4hep import _import_module
        from dd4hep import import_units
        from dd4hep import import_tgeo
        
        logger.info("Modules imported successfully.")
        
        # Set up the kernel
        kernel = DD4hepSimulation()
        logger.info("Kernel initialized.")
        
        # Load geometry from a file (example path)
        geometry_file = "geometry.xml"
        if not os.path.exists(geometry_file):
            logger.warning(f"Geometry file '{geometry_file}' not found. Using default geometry.")
            geometry_file = None
        
        import_geometry(geometry_file)
        logger.info("Geometry loaded.")
        
        # Import constants
        constants = importConstants()
        logger.info("Constants imported.")
        
        # Configure Geant4 interface
        setOption("Geant4Verbose", False)
        setOption("Geant4Verbose", True)  # Enable verbose for debugging if needed
        logger.info("Geant4 interface configured.")
        
        # Set up tracking field
        _set("TrackingField", "0")
        logger.info("Tracking field configured.")
        
        # Set up event actions
        setOption("EventAction", "MyEventAction")
        logger.info("Event actions configured.")
        
        # Set up particle gun
        setOption("ParticleGun", "MyParticleGun")
        logger.info("Particle gun configured.")
        
        # Handle simulation particles
        enableDetailedHitsAndParticleInfo()
        logger.info("Detailed hits and particle info enabled.")
        
        # Build the physics list
        physics_list = kernel.buildPhysicsList()
        logger.info("Physics list built.")
        
        # Start the engine
        logger.info("Starting simulation engine...")
        run()
        logger.info("Simulation completed.")
        
    except Exception as e:
        logger.error(f"An error occurred during simulation: {e}")
        raise

if __name__ == "__main__":
    run_dd4hep_simulation()