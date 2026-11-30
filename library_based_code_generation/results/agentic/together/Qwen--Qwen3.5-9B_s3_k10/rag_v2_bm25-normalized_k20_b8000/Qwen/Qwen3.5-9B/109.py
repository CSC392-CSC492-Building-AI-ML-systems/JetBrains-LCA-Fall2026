from pyscf import gto, scf, cc, dft
from pyscf.pbc import gto as pbc_gto
from pyscf.pbc import scf as pbc_scf
from pyscf.pbc import cc as pbc_cc
from pyscf.pbc import kpoint
import numpy as np

# Define a simple periodic system (water molecule in a box)
cell = pbc_gto.M(
    atom='''
    O  0.0  0.0  0.0
    H  0.757  0.586  0.0
    H -0.757  0.586  0.0
    ''',
    a=[10.0, 10.0, 10.0],
    basis='sto-3g',
    verbose=4
)

# Create a supercell
supercell = cell.copy()
supercell.a = [20.0, 20.0, 20.0]  # Larger box for supercell
supercell.build()

# Define k-point grid
kpts = kpoint.KRGrid(2, 2, 2)
kpts = kpts.get_kpts(supercell)

# Gamma point calculation
gamma_kpts = kpoint._Gamma(supercell)
gamma_kpts = gamma_kpts.get_kpts(supercell)

# Hartree-Fock calculation
mf_gamma = pbc_scf.RHF(supercell).run()
mf_gamma = pbc_scf.KRHF(supercell, kpts=gamma_kpts).run()

# Hartree-Fock with k-points
mf_k = pbc_scf.KRHF(supercell, kpts=kpts).run()

# CCSD calculation at Gamma point
ccsd_gamma = pbc_cc.CCSD(mf_gamma)
ccsd_gamma.kernel()

# CCSD calculation with k-points
ccsd_k = pbc_cc.KRCCSD(mf_k, kpts=kpts)
ccsd_k.kernel()

# EOM-CCSD calculations
eom_gamma = pbc_cc.EOMCCSD(mf_gamma)
eom_gamma.kernel()

eom_k = pbc_cc.EOMCCSD(mf_k, kpts=kpts)
eom_k.kernel()

# Extract energies
e_gamma_mf = mf_gamma.e_tot
e_k_mf = mf_k.e_tot

e_gamma_ccsd = ccsd_gamma.e_corr + e_gamma_mf
e_k_ccsd = ccsd_k.e_corr + e_k_mf

# EOM energies (IP and EA approximated by ground state for simplicity in this demo)
# In a full implementation, you would extract specific roots
e_gamma_eom = eom_gamma.e_corr + e_gamma_mf
e_k_eom = eom_k.e_corr + e_k_mf

# Calculate differences
diff_mf = e_k_mf - e_gamma_mf
diff_ccsd = e_k_ccsd - e_gamma_ccsd
diff_eom = e_k_eom - e_gamma_eom

print(f"Mean-field difference (k - gamma): {diff_mf:.6f}")
print(f"CCSD difference (k - gamma): {diff_ccsd:.6f}")
print(f"EOM-CCSD difference (k - gamma): {diff_eom:.6f}")