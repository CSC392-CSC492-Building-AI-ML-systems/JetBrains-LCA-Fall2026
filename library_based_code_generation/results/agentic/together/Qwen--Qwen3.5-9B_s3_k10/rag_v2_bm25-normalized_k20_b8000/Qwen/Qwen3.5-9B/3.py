from pyscf import gto, scf, lib
import numpy as np
import os

# Define molecule
mol = gto.M(
    atom = [
        ['O', (0, 0, 0)],
        ['H', (0, 0, 0.757)],
        ['H', (0, 0.586, -0.613)],
    ],
    basis = 'sto-3g',
    unit = 'Angstrom',
    verbose = 4
)

# Perform two state calculations with DFT
# State 1: Ground state
mf1 = scf.RKS(mol)
mf1.xc = 'b3lyp'
mf1.kernel()
mf1.check_output()
mf1.save_chkfile('chk1.chk')

# State 2: Excited state approximation (using different initial guess or symmetry breaking if needed, 
# but for this demo we use a simple perturbation or just re-run with different seed to get different orbitals)
# For demonstration, we will create a slightly perturbed molecule to get different orbitals
mol2 = mol.copy()
mol2.atom[0][0] += 0.1  # Slightly move Oxygen
mf2 = scf.RKS(mol2)
mf2.xc = 'b3lyp'
mf2.kernel()
mf2.check_output()
mf2.save_chkfile('chk2.chk')

# Read MO coefficients and occupation numbers
from pyscf import dft
from pyscf.lib import logger

# Load chkfile 1
mf1_loaded = scf.chkfile.load('chk1.chk', 'mo')
mo1 = mf1_loaded['mo']
occ1 = mf1_loaded['occ']

# Load chkfile 2
mf2_loaded = scf.chkfile.load('chk2.chk', 'mo')
mo2 = mf2_loaded['mo']
occ2 = mf2_loaded['occ']

# Calculate overlap between two determinants
# Assuming both are closed shell singlets
norb = mo1.shape[1]
det_overlap = np.dot(mo1.T, mo2)
det_overlap_sq = np.sum(np.abs(det_overlap)**2)

# Construct density matrices
# For closed shell, density matrix is 2 * sum(occ_i * phi_i * phi_i^T)
dm1 = np.zeros((norb, norb), dtype=complex)
for i in range(norb):
    if occ1[i] > 0:
        dm1 += occ1[i] * np.outer(mo1[:, i], mo1[:, i].conj())

dm2 = np.zeros((norb, norb), dtype=complex)
for i in range(norb):
    if occ2[i] > 0:
        dm2 += occ2[i] * np.outer(mo2[:, i], mo2[:, i].conj())

# Calculate one-electron and two-electron part contributions
# We need to get integrals from the original molecule (using mol1)
mf1_int = scf.RKS(mol)
mf1_int.xc = 'b3lyp'
mf1_int.kernel()
h1 = mf1_int.h1e
eri = mf1_int.intor('int2e', ao_pureimag=False)

# One-electron contribution to energy difference
e1_diff = np.trace(h1 @ (dm1 - dm2))

# Two-electron contribution
# Using simplified formula for closed shell
e2_diff = 0.5 * np.einsum('ijkl,ij,kl->', eri, dm1, dm2) - 0.5 * np.einsum('ijkl,ij,kl->', eri, dm2, dm1)

# Calculate new total energy (approximate)
e1_total = mf1.e_tot
e2_total = mf2.e_tot
# This is a simplified model; actual effective coupling requires more rigorous diabatic state definition
# Here we assume the coupling is related to the off-diagonal element in the Hamiltonian matrix
# In a real scenario, you would diagonalize the Hamiltonian matrix in the diabatic basis

# Calculate effective electronic coupling
# Simple approximation: coupling is half the energy difference if we assume symmetric diabatic states
# Or more accurately, if we have Hamiltonian matrix H = [[E1, V], [V*, E2]]
# Then V = (E1 - E2) / 2 if we assume the diagonal elements are the adiabatic energies
# But here we are calculating coupling between two determinants
# Let's assume the coupling is the off-diagonal element in the Hamiltonian matrix constructed from these states
# For this demo, we'll use a simplified formula based on the overlap and energy difference
V_eff = 0.5 * (e1_total - e2_total) * det_overlap_sq

# Print results
print("Overlap between determinants:", det_overlap_sq)
print("One-electron energy difference:", e1_diff)
print("Two-electron energy difference:", e2_diff)
print("Total energy difference:", e1_total - e2_total)
print("Effective electronic coupling:", V_eff)

# Remove chkfiles
if os.path.exists('chk1.chk'):
    os.remove('chk1.chk')
if os.path.exists('chk2.chk'):
    os.remove('chk2.chk')