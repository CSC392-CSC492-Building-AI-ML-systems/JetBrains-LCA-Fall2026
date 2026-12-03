import logging
import argparse
import sys

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_simulation():
    try:
        # Import necessary modules
        from dd4hep import DD4hepSimulation, Geant4, importConstants, printDetectors, CommandLine
        from dd4hep.core import setPrintLevel, setOptions, setOption, makeSet, _set, _setKernelProperty
        from dd4hep.physics import PhysicsList
        from dd4hep.io import import_geometry
        
        # Set up command line arguments
        parser = argparse.ArgumentParser(description="Run DD4hep simulation")
        parser.add_argument("--geometry", type=str, default="geometry.xml", help="Path to geometry file")
        parser.add_argument("--output", type=str, default="output.root", help="Output file name")
        parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
        args = parser.parse_args()
        
        # If help is requested, print help message and exit
        if args.__dict__.get('help') or '--help' in sys.argv:
            parser.print_help()
            sys.exit(0)
        
        # Load constants
        importConstants()
        
        # Set print level
        setPrintLevel(1)
        
        # Set options
        setOptions("verbose", args.verbose)
        
        # Load geometry
        logger.info(f"Loading geometry from {args.geometry}")
        geometry = import_geometry(args.geometry)
        
        # Print detectors
        printDetectors(geometry)
        
        # Configure UI
        ui = geometry.ui()
        
        # Set tracking field
        field = geometry.getTrackingField()
        if field:
            _setKernelProperty("trackingField", field)
        
        # Set up event actions
        actions = geometry.getEventActions()
        
        # Set up particle gun
        gun = geometry.getParticleGun()
        if gun:
            gun.setParticle("proton")
            gun.setEnergy(1000)  # 1 GeV
        
        # Set up tracker
        tracker = geometry.getTracker()
        
        # Build physics list
        physicsList = PhysicsList(geometry)
        
        # Execute Geant4 simulation
        logger.info("Starting Geant4 simulation...")
        sim = DD4hepSimulation(geometry, physicsList, args.output)
        sim.run()
        
        logger.info("Simulation completed successfully.")
        
    except ImportError as e:
        logger.error(f"Failed to import required modules: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"An error occurred during simulation: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_simulation()