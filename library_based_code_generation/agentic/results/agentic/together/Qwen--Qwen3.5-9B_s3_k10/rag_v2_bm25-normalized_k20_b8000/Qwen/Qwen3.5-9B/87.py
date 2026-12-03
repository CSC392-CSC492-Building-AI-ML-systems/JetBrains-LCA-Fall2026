from pymapdl import mapdl

# Launch MAPDL
mapdl = mapdl.start()

# Enter pre-processor
mapdl.prep7()

# Create first block (Block 1)
mapdl.block(0, 10, 0, 10, 0, 10)

# Mesh Block 1 with tetrahedral elements
mapdl.et(1, 10)  # Solid185 (tetrahedral)
mapdl.vatt(1, 1)
mapdl.vmesh(1)

# Create second block (Block 2) above the first one, ensuring no touch
# Block 1 is from Z=0 to Z=10. Block 2 will be from Z=15 to Z=25.
mapdl.block(0, 10, 0, 10, 15, 25)

# Mesh Block 2 with quadratic hexahedral elements
mapdl.et(2, 186)  # Solid186 (quadratic hexahedral)
mapdl.vatt(2, 2)
mapdl.vmesh(2)

# Select all elements at the intersection area (top of Block 1 and bottom of Block 2)
# Since they don't touch physically, we define contact pairs based on geometry proximity.
# We will select the top surface of Block 1 and bottom surface of Block 2.

# Select top nodes of Block 1 (Z=10)
mapdl.select('loc', 'z', 10)
mapdl.esel('s', 'node')
mapdl.esel('s', 'type', 1)
top_nodes_1 = mapdl.nsel('s', 'loc', 'z', 10)

# Select bottom nodes of Block 2 (Z=15)
mapdl.select('loc', 'z', 15)
mapdl.esel('s', 'node')
mapdl.esel('s', 'type', 2)
bottom_nodes_2 = mapdl.nsel('s', 'loc', 'z', 15)

# Generate contact elements using Nodal Contact
# Define contact pair: Target (Block 1 top) and Contactor (Block 2 bottom)
mapdl.nsel('all')
mapdl.nsel('s', 'loc', 'z', 10)
mapdl.nsel('r', 'type', 1)
target_nodes = mapdl.nsel('s', 'loc', 'z', 10)

mapdl.nsel('all')
mapdl.nsel('s', 'loc', 'z', 15)
mapdl.nsel('r', 'type', 2)
contactor_nodes = mapdl.nsel('s', 'loc', 'z', 15)

# Create nodal contact
mapdl.nsel('all')
mapdl.nsel('s', 'loc', 'z', 10)
mapdl.nsel('r', 'type', 1)
mapdl.cnode('t', 1)  # Target node set
mapdl.nsel('all')
mapdl.nsel('s', 'loc', '15')
mapdl.nsel('r', 'type', 2)
mapdl.cnode('c', 2)  # Contactor node set

# Plot contact element pairs as wire-frame
mapdl.plplot()
mapdl.plplot('wire')

# Stop MAPDL
mapdl.exit()