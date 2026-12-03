import argparse
import logging
from dd4hep import DD4hepSimulation, setupTrackingField, setupUserPhysics, commandsPreRun, commandsPostRun, commandsInitialize, commandsTerminate, commandsConfigure, _kernel_terminate, enableDetailedHitsAndParticleInfo, mapActions, GeneratorAction, run, get_unbound_function, compileAClick, addParametersToRunHeader

def display_help():
    print("DD4hep Simulation Setup")
    print("Usage: python script.py [options]")
    print("Options:")
    print("  --help          Show this help message and exit")
    print("  --geometry      Path to the geometry file (default: 'geometry.xml')")
    print("  --verbose       Enable verbose logging")
    print("  --visualize     Enable visualization")
    print("  --max-events    Maximum number of events to process (default: 10)")

def setup_logger(verbose):
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO)
    return logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="DD4hep Simulation Runner")
    parser.add_argument("--geometry", default="geometry.xml", help="Path to the geometry file")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument("--visualize", action="store_true", help="Enable visualization")
    parser.add_argument("--max-events", type=int, default=10, help="Maximum number of events")
    
    args = parser.parse_args()
    
    logger = setup_logger(args.verbose)
    logger.info("Starting DD4hep simulation setup...")
    
    sim = DD4hepSimulation()
    
    # Configure kernel and parameters
    commandsConfigure(sim)
    addParametersToRunHeader(sim, "Simulation", "DD4hep Test")
    
    # Load geometry
    sim.loadGeometry(args.geometry)
    logger.info(f"Loaded geometry from {args.geometry}")
    
    # Setup tracking field (Magnetic Field)
    setupTrackingField(sim)
    logger.info("Magnetic field tracking configured.")
    
    # Setup user physics
    setupUserPhysics(sim)
    logger.info("User physics list configured.")
    
    # Setup random generator
    sim.randomGenerator = get_unbound_function("RandomGenerator", sim)
    sim.randomGenerator.setSeed(12345)
    
    # Setup generator actions
    gen_action = GeneratorAction(sim)
    mapActions(sim, gen_action)
    
    # Enable detailed hits and particle info
    enableDetailedHitsAndParticleInfo(sim)
    
    # Setup I/O
    sim.setupIO()
    
    # Setup detectors
    sim.setupDetectors()
    
    # Build physics list
    sim.buildPhysicsList()
    
    # Add special particle types
    sim.addSpecialParticleTypes()
    
    # Set global range cut
    sim.setGlobalRangeCut(0.1)
    
    # Configure visualization if enabled
    if args.visualize:
        sim.enableVisualization()
        logger.info("Visualization enabled.")
    
    # Setup commands
    commandsPreRun(sim)
    commandsInitialize(sim)
    commandsPostRun(sim)
    commandsTerminate(sim)
    
    # Run simulation
    logger.info(f"Running simulation for up to {args.max_events} events...")
    run(sim, args.max_events)
    
    # Terminate kernel
    _kernel_terminate(sim)
    logger.info("Simulation terminated successfully.")

if __name__ == "__main__":
    main()