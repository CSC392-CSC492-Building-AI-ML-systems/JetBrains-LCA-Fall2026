from pyscf.pbc.gto import Cell
from pyscf.pbc import kpoint
from pyscf.pbc.scf import uhf, ghf
from pyscf.pbc.dft import rks
from pyscf.pbc.tools import mp2

# Define system parameters
a = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]
atom = 'H 0 0 0; H 2 2 2'
basis = 'sto-3g'
pseudo = None
unit = 'Angstrom'
verbosity = 4

# Create cell
cell = Cell(atom, basis, pseudo, a, unit, verbosity)
cell.build()

# Define k-points
kpts = kpoint.generate_kpts(cell, 2, 2, 2)
kpts_single = kpoint.generate_kpts(cell, 1, 1, 1)

# KHF and KMP2 with 2x2x2 k-points
kpts_khf = kpoint.KPoints(cell, kpts)
kpts_khf.set_kspace_grid()
khf = cell.KRHF(kpts_khf)
khf.kernel()
print(f"KHF Energy per unit cell (2x2x2): {khf.e_tot}")

kpts_kmp2 = kpoint.KPoints(cell, kpts)
kpts_kmp2.set_kspace_grid()
kmp2 = cell.KMP2(kpts_kmp2, khf)
kmp2.kernel()
print(f"KMP2 Energy per unit cell (2x2x2): {kmp2.e_tot}")

# KHF and KMP2 with single k-point
kpts_single_khf = kpoint.KPoints(cell, kpts_single)
kpts_single_khf.set_kspace_grid()
khf_single = cell.KRHF(kpts_single_khf)
khf_single.kernel()
print(f"KHF Energy per unit cell (1x1x1): {khf_single.e_tot}")

kpts_single_kmp2 = kpoint.KPoints(cell, kpts_single)
kpts_single_kmp2.set_kspace_grid()
kmp2_single = cell.KMP2(kpts_single_kmp2, khf_single)
kmp2_single.kernel()
print(f"KMP2 Energy per unit cell (1x1x1): {kmp2_single.e_tot}")

# RHF single k-point calculation
rks_obj = cell.RKS()
rks_obj.kernel()
print(f"RHF Energy per unit cell: {rks_obj.e_tot}")

# RMP2 at k-point
kpts_rmp2 = kpoint.KPoints(cell, kpts_single)
kpts_rmp2.set_kspace_grid()
rmp2 = cell.RMP2(kpts_rmp2, rks_obj)
rmp2.kernel()
print(f"RMP2 Energy per unit cell at k-point: {rmp2.e_tot}")

# Generate 1st and 2nd order RDMs for RHF
nmo = rks_obj.mo_energy.size
nocc = sum(1 for e in rks_obj.mo_occ if e > 0.5)
dm1 = rks_obj.make_rdm1()
dm2 = rks_obj.make_rdm2()

# Calculate total energy from RDMs
e_from_rdm = 0.5 * sum(rks_obj.h1n() * dm1) + 0.5 * sum(rks_obj.h2n() * dm2)
print(f"Total Energy from RDMs (RHF): {e_from_rdm}")

# Convert to UHF
uhf_obj = cell.UHF()
uhf_obj = uhf_obj.from_rks(rks_obj)
uhf_obj.kernel()

# UMP2 at k-point
kpts_ump2 = kpoint.KPoints(cell, kpts_single)
kpts_ump2.set_kspace_grid()
ump2 = cell.UMP2(kpts_ump2, uhf_obj)
ump2.kernel()
print(f"UMP2 Energy per unit cell at k-point: {ump2.e_tot}")

# Generate 1st and 2nd order RDMs for UHF
dm1_uhf = uhf_obj.make_rdm1()
dm2_uhf = uhf_obj.make_rdm2()
e_from_rdm_uhf = 0.5 * sum(uhf_obj.h1n() * dm1_uhf) + 0.5 * sum(uhf_obj.h2n() * dm2_uhf)
print(f"Total Energy from RDMs (UHF): {e_from_rdm_uhf}")

# Convert to GHF
ghf_obj = cell.GHF()
ghf_obj = ghf_obj.from_rks(rks_obj)
ghf_obj.kernel()

# GMP2 at k-point
kpts_gmp2 = kpoint.KPoints(cell, kpts_single)
kpts_gmp2.set_kspace_grid()
gmp2 = cell.GMP2(kpts_gmp2, ghf_obj)
gmp2.kernel()
print(f"GMP2 Energy per unit cell at k-point: {gmp2.e_tot}")

# Generate 1st and 2nd order RDMs for GHF
dm1_ghf = ghf_obj.make_rdm1()
dm2_ghf = ghf_obj.make_rdm2()
e_from_rdm_ghf = 0.5 * sum(ghf_obj.h1n() * dm1_ghf) + 0.5 * sum(ghf_obj.h2n() * dm2_ghf)
print(f"Total Energy from RDMs (GHF): {e_from_rdm_ghf}")