from pymapdl import mapdl

# Launch MAPDL
mapdl.clear()
mapdl.run()

# Enter pre-processor
mapdl.prep7()

# Create first block (Volume 1)
# Coordinates: X from 0 to 10, Y from 0 to 10, Z from 0 to 10
mapdl.block(0, 10, 0, 10, 0, 10)

# Mesh first block with tetrahedral elements
mapdl.et(1, 10)  # Solid185 (Tetrahedral)
mapdl.vatt(1, 1)  # Set element type for volume 1
mapdl.vmesh(1)

# Create second block (Volume 2) above the first one
# Coordinates: X from 0 to 10, Y from 0 to 10, Z from 15 to 25 (Gap of 5 units)
mapdl.block(0, 10, 0, 10, 15, 25)

# Mesh second block with quadratic hexahedral elements
mapdl.et(2, 186)  # Solid186 (Quadratic Hexahedral)
mapdl.vatt(2, 2)  # Set element type for volume 2
mapdl.vmesh(2)

# Select all elements at the intersection between the two blocks
# Since the blocks do not touch physically, we need to define contact pairs based on geometry proximity
# However, the instruction asks to select elements at the intersection. 
# In this specific setup (gap of 5), there is no geometric intersection. 
# To fulfill the requirement of generating contact elements and plotting overlapping pairs,
# we will define a contact pair where the bottom face of the top block contacts the top face of the bottom block.
# We will select the top surface of the bottom block and the bottom surface of the top block.

# Select top face of the bottom block (Volume 1, Z=10)
mapdl.allsel()
mapdl.vsel('s', 'loc', 'z', 10)
mapdl.allsel()
mapdl.esel('s', 'node')
mapdl.esel('s', 'loc', 'z', 10)
top_bottom_nodes = mapdl.selected_elements()

# Select bottom face of the top block (Volume 2, Z=15)
mapdl.allsel()
mapdl.vsel('s', 'loc', 'z', 15)
mapdl.allsel()
mapdl.esel('s', 'node')
mapdl.esel('s', 'loc', 'z', 15)
bottom_top_nodes = mapdl.selected_elements()

# Generate contact elements
# Define contact pair: Target (bottom of top block) and Contact (top of bottom block)
# Note: In standard contact, the target is usually the stationary or master surface.
# Here we create a general contact pair.
mapdl.allsel()
mapdl.nsel('s', 'loc', 'z', 15)  # Nodes at Z=15 (Bottom of top block)
mapdl.nsel('a', 'loc', 'z', 10)  # Nodes at Z=10 (Top of bottom block)
mapdl.nsel('r', 'loc', 'z', 15)  # Reset selection to Z=15 for target
mapdl.nsel('r', 'loc', 'z', 10)  # Reset selection to Z=10 for contact

# Create contact pair
mapdl.cpcreate(1, 'node', 'all')  # Create contact pair 1
mapdl.cpcreate(2, 'node', 'all')  # Create target pair 2 (This logic needs adjustment for specific nodes)

# Correct approach for contact pair creation with specific nodes:
# Select nodes for contact surface (Z=10)
mapdl.allsel()
mapdl.nsel('s', 'loc', 'z', 10)
mapdl.cpcreate(1, 'node', 'all')  # Contact pair 1 (Target)

# Select nodes for target surface (Z=15)
mapdl.allsel()
mapdl.nsel('s', 'loc', 'z', 15)
mapdl.cpcreate(2, 'node', 'all')  # Contact pair 2 (Contact)

# Define contact keyopt for general contact
mapdl.kpopt(1, 1, 1)  # Contact pair 1
mapdl.kpopt(2, 1, 1)  # Contact pair 2

# Generate contact elements
mapdl.cgen(1, 2)  # Generate contact elements between pair 1 and 2

# Plot the contact element pairs as a wire-frame
mapdl.plplot()
mapdl.plplot('wire')

# Stop MAPDL
mapdl.exit()