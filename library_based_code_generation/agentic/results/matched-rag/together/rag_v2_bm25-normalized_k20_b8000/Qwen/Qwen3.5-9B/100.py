from dd4hep import DD4hepSimulation, Geant4, setupUserParticleHandler, tracker, setupTracker

# Initialize the simulation
sim = DD4hepSimulation()

# Load geometry from the specified directory
sim.loadGeometry("DD4hepExamplesINSTALL/geometry.xml")

# Get the kernel and detector description
kernel = sim.getKernel()
det = kernel.getDetector()

# Import constants from the detector description
from dd4hep import constants
c = constants

# Set up Geant4 instance
g4 = Geant4()

# Configure the user interface
g4.setUI("/gun /eventAction /trackingAction /physicsAction")

# Set up the particle gun
g4.setParticleGun("gamma", energy=5.0, unit="keV", multiplicity=1)

# Set up the tracker
setupTracker(g4, det)

# Set up the physics list
g4.setPhysicsList("FTFP_BERT")
g4.addParticleGroup("all")
g4.addProcess("hadronic")
g4.addProcess("electromagnetic")
g4.addProcess("decay")

# Enable detailed hits and particle info
g4.enableDetailedHitsAndParticleInfo()

# Execute the simulation
sim.execute()