from dd4hep import DD4hepSimulation, Geant4, setupUserParticleHandler, tracker, setupTracker

# Initialize the simulation
sim = DD4hepSimulation()

# Load geometry from the specified directory
sim.loadGeometry("DD4hepExamplesINSTALL/geometry.xml")

# Get the kernel and detector description
kernel = sim.getKernel()
det = kernel.getDetector()

# Import constants from the detector description
# Example: accessing a constant named 'MyConstant'
# my_const = det.getConstant("MyConstant")

# Set up Geant4 instance
g4 = Geant4()

# Configure the user interface
g4.setUI("/run/beamOn 10")

# Set up tracking field
g4.setField(det.getGlobalField())

# Set up event actions
g4.addEventAction("MyEventAction")

# Set up particle gun
gun = g4.setGun()
gun.setParticle("gamma")
gun.setEnergy(5.0)  # 5 keV
gun.setMultiplicity(1)

# Set up tracker
setupTracker(g4, det)

# Set up physics list
physics = g4.setPhysics()
physics.addParticleGroup("all")
physics.addProcess("G4EmStandardPhysics_option4")
physics.addProcess("G4Decay")

# Enable detailed hits and particle info
g4.enableDetailedHitsAndParticleInfo()

# Execute the simulation
sim.execute()