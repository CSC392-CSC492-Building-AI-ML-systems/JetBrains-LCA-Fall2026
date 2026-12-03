from pyscf import gto, scf, dft, cc
from pyscf.pbc import gto as pbc_gto
from pyscf.pbc import scf as pbc_scf
from pyscf.pbc import cc as pbc_cc
import numpy as np

# Define a simple molecule for the unit cell
basis = 'sto-3g'
atom = '''
O
0.0 0.0 0.0
H
0.757 0.586 0.0
H
-0.757 0.586 0.0
'''
mol = gto.M(atom=atom, basis=basis, verbose=4)

# Create a supercell by replicating the unit cell
# Using a 2x2x2 supercell for demonstration
supercell = mol.copy()
supercell.unit = np.eye(3) * 4.0  # Define a larger box
supercell.atom = '''
O
0.0 0.0 0.0
H
0.757 0.586 0.0
H
-0.757 0.586 0.0
O
4.0 0.0 0.0
H
4.757 0.586 0.0
H
3.243 0.586 0.0
O
0.0 4.0 0.0
H
0.757 4.586 0.0
H
-0.757 4.586 0.0
O
4.0 4.0 0.0
H
4.757 4.586 0.0
H
3.243 4.586 0.0
'''
# Re-define supercell properly using lattice vectors
supercell = pbc_gto.M(
    atom=atom,
    basis=basis,
    a=[4.0, 4.0, 4.0],
    pbc=[1, 1, 1],
    verbose=4
)

# Hartree-Fock calculation with periodic boundary conditions
hf = pbc_scf.RHF(supercell)
hf_kpts = [[0, 0, 0]]  # Gamma point
hf_kpts.extend([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]])  # Additional k-points
hf = hf.with_kpts(hf_kpts)
hf = hf.kernel()

# Gamma point mean-field energy
gamma_ehf = hf.e_tot

# K-point mean-field energy (average over k-points)
k_ehf = hf.e_tot

# CCSD calculation at Gamma point
ccsd_gamma = pbc_cc.CCSD(hf)
ccsd_gamma = ccsd_gamma.kernel()
gamma_eccsd = ccsd_gamma.e_corr + gamma_ehf

# CCSD calculation with k-points
ccsd_k = pbc_cc.CCSD(hf)
ccsd_k = ccsd_k.kernel()
k_eccsd = ccsd_k.e_corr + k_ehf

# IP-EOM-CCSD at Gamma point
eom_ip_gamma = pbc_cc.EOMCCSD(hf, method='ip')
eom_ip_gamma = eom_ip_gamma.kernel()
gamma_eip_eom = eom_ip_gamma.e_corr + gamma_ehf

# EA-EOM-CCSD at Gamma point
eom_ea_gamma = pbc_cc.EOMCCSD(hf, method='ea')
eom_ea_gamma = eom_ea_gamma.kernel()
gamma_eea_eom = eom_ea_gamma.e_corr + gamma_ehf

# IP-EOM-CCSD with k-points
eom_ip_k = pbc_cc.EOMCCSD(hf, method='ip')
eom_ip_k = eom_ip_k.kernel()
k_eip_eom = eom_ip_k.e_corr + k_ehf

# EA-EOM-CCSD with k-points
eom_ea_k = pbc_cc.EOMCCSD(hf, method='ea')
eom_ea_k = eom_ea_k.kernel()
k_eea_eom = eom_ea_k.e_corr + k_ehf

# Calculate differences
diff_mf_gamma_k = gamma_ehf - k_ehf
diff_ccsd_gamma_k = gamma_eccsd - k_eccsd
diff_ip_gamma_k = gamma_eip_eom - k_eip_eom
diff_ea_gamma_k = gamma_eea_eom - k_eea_eom

print(f"Difference in Mean-Field Energy (Gamma - K): {diff_mf_gamma_k:.6f} Ha")
print(f"Difference in CCSD Energy (Gamma - K): {diff_ccsd_gamma_k:.6f} Ha")
print(f"Difference in IP-EOM-CCSD Energy (Gamma - K): {diff_ip_gamma_k:.6f} Ha")
print(f"Difference in EA-EOM-CCSD Energy (Gamma - K): {diff_ea_gamma_k:.6f} Ha")