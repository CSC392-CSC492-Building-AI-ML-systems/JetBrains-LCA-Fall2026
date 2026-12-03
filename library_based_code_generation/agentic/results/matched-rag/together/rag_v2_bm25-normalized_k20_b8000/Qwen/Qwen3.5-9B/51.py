from pyscf import gto, scf, dft, cc
import numpy as np

# Define system parameters
cell = gto.M(
    atom = 'C 0 0 0; C 1.5 1.5 1.5',
    basis = 'sto-3g',
    unit = 'Angstrom',
    a = [5.0, 5.0, 5.0],
    b = [5.0, 5.0, 5.0],
    c = [5.0, 5.0, 5.0],
    angle = 90,
    axis = 'xyz'
)

# Define k-point grid
kpts = [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], 
        [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5], [0.5, 0.5, 0.5]]

# 2x2x2 k-point sampling
kpts_2x2x2 = [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5],
              [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5], [0.5, 0.5, 0.5]]

# Perform KHF and KCCSD calculations with 2x2x2 k-points
print("=== KHF and KCCSD with 2x2x2 k-points ===")
for kpt in kpts_2x2x2:
    kpts_list = [kpt]
    cell_k = cell.copy()
    cell_k.set_kpts(kpts_list)
    
    # KHF
    khf = scf.KRHF(cell_k)
    khf.kernel()
    print(f"KHF Energy at kpt {kpt}: {khf.e_tot:.6f}")
    
    # KCCSD
    kccsd = cc.KRCCSD(cell_k)
    kccsd.kernel()
    print(f"KCCSD Energy at kpt {kpt}: {kccsd.e_tot:.6f}")

# Single k-point calculation (Gamma point)
print("\n=== KHF and KCCSD with single k-point (Gamma) ===")
kpt_single = [0, 0, 0]
cell_single = cell.copy()
cell_single.set_kpts([kpt_single])

# KHF
khf_single = scf.KRHF(cell_single)
khf_single.kernel()
print(f"KHF Energy at kpt {kpt_single}: {khf_single.e_tot:.6f}")

# KCCSD
kccsd_single = cc.KRCCSD(cell_single)
kccsd_single.kernel()
print(f"KCCSD Energy at kpt {kpt_single}: {kccsd_single.e_tot:.6f}")

# Single k-point calculation using RHF method, run RCCSD
print("\n=== RHF and RCCSD with single k-point ===")
rhf = scf.RHF(cell_single)
rhf.kernel()
print(f"RHF Energy at kpt {kpt_single}: {rhf.e_tot:.6f}")

# RCCSD
rccsd = cc.RCCSD(rhf)
rccsd.kernel()
print(f"RCCSD Energy at kpt {kpt_single}: {rccsd.e_tot:.6f}")

# Calculate RCCSD energy based on CCSD density matrices
dm = rccsd.make_rdm1()
dm2 = rccsd.make_rdm2()
energy_from_dm = cc.energy(rhf, dm, dm2)
print(f"RCCSD Energy from density matrices: {energy_from_dm:.6f}")

# Convert RHF to UHF, run UCCSD
print("\n=== UHF and UCCSD with single k-point ===")
uhf = scf.UHF(cell_single)
uhf.kernel()
print(f"UHF Energy at kpt {kpt_single}: {uhf.e_tot:.6f}")

# UCCSD
uccsd = cc.UCCSD(uhf)
uccsd.kernel()
print(f"UCCSD Energy at kpt {kpt_single}: {uccsd.e_tot:.6f}")

# Calculate UCCSD energy based on CCSD density matrices
dm_uhf = uccsd.make_rdm1()
dm2_uhf = uccsd.make_rdm2()
energy_uhf_from_dm = cc.energy(uhf, dm_uhf, dm2_uhf)
print(f"UCCSD Energy from density matrices: {energy_uhf_from_dm:.6f}")

# Convert UHF to GHF, run GCCSD
print("\n=== GHF and GCCSD with single k-point ===")
ghf = scf.GHF(cell_single)
ghf.kernel()
print(f"GHF Energy at kpt {kpt_single}: {ghf.e_tot:.6f}")

# GCCSD
gccsd = cc.GCCSD(ghf)
gccsd.kernel()
print(f"GCCSD Energy at kpt {kpt_single}: {gccsd.e_tot:.6f}")

# Calculate GCCSD energy based on CCSD density matrices
dm_ghf = gccsd.make_rdm1()
dm2_ghf = gccsd.make_rdm2()
energy_ghf_from_dm = cc.energy(ghf, dm_ghf, dm2_ghf)
print(f"GCCSD Energy from density matrices: {energy_ghf_from_dm:.6f}")