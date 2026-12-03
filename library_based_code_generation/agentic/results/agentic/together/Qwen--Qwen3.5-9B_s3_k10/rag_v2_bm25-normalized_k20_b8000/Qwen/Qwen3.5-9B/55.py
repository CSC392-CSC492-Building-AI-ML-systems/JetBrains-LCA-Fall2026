import argparse
import logging
from dd4hep import DD4hepSimulation, setupTrackingField, setupUserPhysics, commandsPreRun, commandsPostRun, commandsInitialize, commandsTerminate, commandsConfigure, _kernel_terminate, enableDetailedHitsAndParticleInfo, get_unbound_function, mapActions, run, GeneratorAction, MagneticField

def display_help():
    print("DD4hep Simulation Setup")
    print("Usage: python script.py [options]")
    print("Options:")
    print("  --geometry <file>  Path to the geometry file")
    print("  --verbose          Enable verbose logging")
    print("  --visualize        Enable visualization")
    print("  --help             Show this help message")

def setup_logger(verbose):
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO)
    return logging.getLogger("DD4hepSim")

def main():
    parser = argparse.ArgumentParser(description="DD4hep Simulation Runner")
    parser.add_argument("--geometry", type=str, default="detector.xml", help="Path to the geometry file")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument("--visualize", action="store_true", help="Enable visualization")
    args = parser.parse_args()

    logger = setup_logger(args.verbose)
    logger.info("Starting DD4hep simulation setup...")

    # Initialize simulation
    sim = DD4hepSimulation()

    # Configure kernel
    commandsConfigure(sim)

    # Setup tracking field (Magnetic Field)
    field = MagneticField()
    setupTrackingField(sim, field)

    # Setup user physics
    setupUserPhysics(sim)

    # Load geometry
    sim.loadGeometry(args.geometry)

    # Setup random generator
    sim.setupRandomGenerator()

    # Setup event actions
    sim.setupEventActions()

    # Setup I/O
    sim.setupIO()

    # Setup generator actions
    sim.setupGeneratorActions()

    # Handle simulation particles
    sim.setupSimulationParticles()

    # Setup detectors
    sim.setupDetectors()

    # Build physics list
    sim.buildPhysicsList()

    # Add special particle types
    sim.addSpecialParticleTypes()

    # Add global range cut
    sim.addGlobalRangeCut()

    # Enable detailed hits and particle info
    enableDetailedHitsAndParticleInfo(sim)

    # Map actions
    mapActions(sim)

    # Setup commands
    commandsPreRun(sim)
    commandsInitialize(sim)
    commandsPostRun(sim)
    commandsTerminate(sim)

    # Visualization setup if enabled
    if args.visualize:
        logger.info("Visualization enabled. Running visualization commands...")
        # Example visualization command placeholder
        # sim.addCommand("visualize", "Enable visualization")

    # Run simulation
    logger.info("Running simulation...")
    run(sim)

    # Terminate kernel
    _kernel_terminate(sim)

    logger.info("Simulation completed successfully.")

if __name__ == "__main__":
    main()