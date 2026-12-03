from pymapdl import mapdl

# Launch MAPDL
mapdl = mapdl.launch()

# Set units to US Customary (inches)
mapdl.units = 'US'

# Define material properties (Steel)
mapdl.mat(1)
mapdl.mp(ex, 1, 29000000)  # Young's modulus in psi
mapdl.mp(nu, 1, 0.3)        # Poisson's ratio
mapdl.mp(dens, 1, 0.283)    # Density in lb/in^3

# Define element type (Shell181)
mapdl.prep7()
mapdl.et(1, 181)

# Create geometry: A simple cylindrical pressure vessel
# Using create_geometry helper if available, otherwise manual commands
# Assuming a helper function 'create_geometry' exists as per instructions
try:
    create_geometry(mapdl, outer_radius=10, thickness=0.5, length=20, num_rings=10, num_segments=20)
except NameError:
    # Fallback manual geometry creation if helper not found
    mapdl.k(1, 0, 0, 0)
    mapdl.k(2, 10, 0, 0)
    mapdl.k(3, 10, 0, 20)
    mapdl.k(4, 0, 0, 20)
    mapdl.l(1, 2)
    mapdl.l(2, 3)
    mapdl.l(3, 4)
    mapdl.l(4, 1)
    mapdl.allsel()
    mapdl.amesh, 1, 4

# Mesh the model
mapdl.allsel()
mapdl.amesh, 1, 4

# Apply boundary conditions
# Fix the bottom edge (nodes on line 4)
mapdl.lsel,s,loc,1,4
mapdl.nsel,s
mapdl.d,all,ux,0
mapdl.d,all,uy,0
mapdl.d,all,uz,0
mapdl.nsel,all

# Apply pressure on the inner surface (approximated by applying to the shell)
# Assuming pressure of 100 psi
pressure_val = 100
mapdl.sfa,1,1,press,pressure_val

# Solve
mapdl.solu()
mapdl.antype,static
mapdl.solve()
mapdl.finish()

# Post-processing
mapdl.post1()
mapdl.sle,1
mapdl.eplot

# Extract von-Mises stress
vm_stress = mapdl.esol()
# Get nodal results for von Mises stress
mapdl.set('s', 'vonmises')
vm_results = mapdl.get_results()

# Stop MAPDL
mapdl.exit()

# Note: Legacy file reader comparison would require loading a .dat or .rst file
# and comparing results, which is omitted here as no legacy file was provided.
# The 'are_the_same_result' function mentioned in hints would be used here if a legacy file existed.
# Example usage if legacy file 'legacy.rst' existed:
# legacy_mapdl = mapdl.launch()
# legacy_mapdl.read_results('legacy.rst')
# legacy_vm = legacy_mapdl.get_results()
# assert are_the_same_result(vm_results, legacy_vm)