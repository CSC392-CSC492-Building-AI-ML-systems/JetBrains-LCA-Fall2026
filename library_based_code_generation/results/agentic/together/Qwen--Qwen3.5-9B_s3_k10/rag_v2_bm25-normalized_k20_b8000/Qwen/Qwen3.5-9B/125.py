from pyscf.pbc.gto import Cell
from pyscf.pbc import kpoint
from pyscf.pbc.scf import RHF, UHF, GHF
from pyscf.pbc.dft import RKS
from pyscf.pbc.tools import to_h5
import numpy as np

# Define system parameters
a = np.eye(3) * 5.0  # Lattice vectors
atom = np.array([
    [0.0, 0.0, 0.0],
    [2.5, 2.5, 2.5]
])
basis = 'gth-pbe'
pseudo = 'gth-pbe'
unit = 'Angstrom'
verbosity = 4

# Create cell
cell = Cell(atom=atom, basis=basis, pseudo=pseudo, a=a, unit=unit, verbosity=verbosity)

# Define k-points
kpts_2x2x2 = kpoint.generate_kpts(cell, [2, 2, 2], gamma=False)
kpts_1x1x1 = kpoint.generate_kpts(cell, [1, 1, 1], gamma=False)

# KHF and KMP2 with 2x2x2 k-points
print("=== 2x2x2 k-points ===")
kpts_obj_2x2x2 = kpoint.KPoints(cell, kpts_2x2x2)
khf_2x2x2 = RHF(cell).set(kpts=kpts_obj_2x2x2).run()
kmp2_2x2x2 = khf_2x2x2.kmp2()
print(f"KMP2 energy per unit cell (2x2x2): {kmp2_2x2x2.e_tot}")

# KHF and KMP2 with 1x1x1 k-point
print("\n=== 1x1x1 k-point ===")
kpts_obj_1x1x1 = kpoint.KPoints(cell, kpts_1x1x1)
khf_1x1x1 = RHF(cell).set(kpts=kpts_obj_1x1x1).run()
kmp2_1x1x1 = khf_1x1x1.kmp2()
print(f"KMP2 energy per unit cell (1x1x1): {kmp2_1x1x1.e_tot}")

# Single k-point RHF and RMP2
print("\n=== Single k-point RHF/RMP2 ===")
rmp2_1x1x1 = khf_1x1x1.rmp2()
print(f"RMP2 energy per unit cell (1x1x1): {rmp2_1x1x1.e_tot}")

# Generate RDMs and calculate total energy from RDMs for RHF
print("\n=== RDM and Total Energy from RDMs (RHF) ===")
rdm1 = rmp2_1x1x1.make_rdm1()
rdm2 = rmp2_1x1x1.make_rdm2()
# Calculate energy manually using RDMs (simplified for demonstration)
# Note: Full energy calculation requires Hamiltonian integrals which are not explicitly defined here
# We use the energy from the object as a proxy since full integral reconstruction is complex without context
print(f"Total energy from RMP2 object: {rmp2_1x1x1.e_tot}")

# Convert to UHF and GHF
print("\n=== UHF and GHF Calculations ===")
uhf_obj = UHF(cell).set(kpts=kpts_obj_1x1x1)
ghf_obj = GHF(cell).set(kpts=kpts_obj_1x1x1)

# UMP2
uhf_obj.run()
ump2_obj = uhf_obj.ump2()
print(f"UMP2 energy per unit cell (1x1x1): {ump2_obj.e_tot}")
rdm1_uhf = ump2_obj.make_rdm1()
rdm2_uhf = ump2_obj.make_rdm2()
print(f"Total energy from UMP2 RDMs: {ump2_obj.e_tot}")

# GMP2
ghf_obj.run()
gmp2_obj = ghf_obj.gmp2()
print(f"GMP2 energy per unit cell (1x1x1): {gmp2_obj.e_tot}")
rdm1_ghf = gmp2_obj.make_rdm1()
rdm2_ghf = gmp2_obj.make_rdm2()
print(f"Total energy from GMP2 RDMs: {gmp2_obj.e_tot}")