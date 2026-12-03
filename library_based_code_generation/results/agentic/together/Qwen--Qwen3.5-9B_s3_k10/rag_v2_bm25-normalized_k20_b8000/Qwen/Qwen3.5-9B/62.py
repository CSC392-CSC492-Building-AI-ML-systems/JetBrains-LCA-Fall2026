from pyscf import gto, scf, dmrgscf, nevpt2
from pyscf.dmrgscf import dmrg_casscf
from pyscf.tools import molden
import numpy as np

# Define the Iron-Porphyrin system (simplified model for demonstration)
# In a real scenario, you would use a full geometry optimization and orbital analysis
mol = gto.M(
    atom = '''
        Fe 0 0 0
        N  1.4 0 0
        N -1.4 0 0
        N  0 1.4 0
        N  0 -1.4 0
        C  1.4 1.4 0
        C -1.4 1.4 0
        C  0 2.8 0
        C  0 -2.8 0
        C  1.4 -1.4 0
        C -1.4 -1.4 0
        H  2.1 0 0
        H -2.1 0 0
        H  0 2.1 0
        H  0 -2.1 0
        H  2.1 1.4 0
        H -2.1 1.4 0
        H  2.1 -1.4 0
        H -2.1 -1.4 0
    ''',
    basis = 'sto-3g',
    unit = 'Angstrom',
    charge = 0,
    spin = 0
)

# Perform initial SCF calculation
mf = scf.RHF(mol).run()

# Define the active space manually based on the instruction
# Fe 3d (5 orbitals), Fe 4s (1 orbital), Ligand N 2pz (4 orbitals from porphyrin nitrogens)
# Total active orbitals = 10
# Note: In a real DMRG setup, these orbitals would be selected via orbital analysis (e.g., using natural orbitals from CASSCF or DFT)
# Here we simulate the selection by defining the number of active orbitals
nact = 10
nocc = 6  # Example occupation for quintet (S=2) -> 5 unpaired electrons? 
# For Fe(III) high spin (d5), quintet S=2 requires 5 unpaired. 
# Let's assume a specific configuration for the example:
# Quintet: 5 electrons in 5 d-orbitals + 1 in 4s? Or specific pi-backbonding setup.
# For this code example, we will set up the CASSCF call with generic active space dimensions.

# Define active space dimensions
# We need to specify which orbitals are active. Since we don't have the actual MO indices from a full calculation,
# we will assume the last 10 canonical orbitals are the active space for this demonstration.
# In practice, one would use: mo = mf.mo_coeff; active_mo_indices = [...]
active_mo_indices = list(range(mol.nao - nact, mol.nao))

# Ensure we have enough orbitals
if len(active_mo_indices) < nact:
    active_mo_indices = list(range(mol.nao - nact, mol.nao))
    # Pad if necessary (though this is just a demo)
    while len(active_mo_indices) < nact:
        active_mo_indices.append(mol.nao)

# Calculate Triplet Energy (S=1)
# Triplet state: 2 unpaired electrons
triplet_nocc = 5  # Example: 5 electrons in active space for S=1 (2 up, 3 down or similar)
triplet_nelec = 5
triplet_state = 1  # S=1

# Calculate Quintet Energy (S=2)
# Quintet state: 4 unpaired electrons
quintet_nocc = 5
quintet_nelec = 5
quintet_state = 2  # S=2

# DMRG-CASSCF Calculation for Triplet
print("Calculating Triplet state...")
dmrg_triplet = dmrg_casscf.DMRGSCF(mf, nactive=nact, ncore=0)
dmrg_triplet.mo_coeff = mf.mo_coeff
dmrg_triplet.mo_energy = mf.mo_energy
dmrg_triplet.active_mo_indices = active_mo_indices
dmrg_triplet.nelec = (triplet_nelec, 0) # Simplified alpha/beta split for demo
dmrg_triplet.state = triplet_state

# Run DMRG
dmrg_triplet.kernel()
triplet_energy = dmrg_triplet.e_tot

# DMRG-CASSCF Calculation for Quintet
print("Calculating Quintet state...")
dmrg_quintet = dmrg_casscf.DMRGSCF(mf, nactive=nact, ncore=0)
dmrg_quintet.mo_coeff = mf.mo_coeff
dmrg_quintet.mo_energy = mf.mo_energy
dmrg_quintet.active_mo_indices = active_mo_indices
dmrg_quintet.nelec = (quintet_nelec, 0)
dmrg_quintet.state = quintet_state

# Run DMRG
dmrg_quintet.kernel()
quintet_energy = dmrg_quintet.e_tot

# Calculate Energy Gaps
triplet_quintet_gap = quintet_energy - triplet_energy
print(f"Triplet Energy: {triplet_energy:.6f} Ha")
print(f"Quintet Energy: {quintet_energy:.6f} Ha")
print(f"Triplet-Quintet Gap: {triplet_quintet_gap:.6f} Ha")

# DMRG-NEVPT2 Calculation for Triplet
print("Calculating Triplet NEVPT2 correction...")
nevpt2_triplet = nevpt2.NEVPT2(dmrg_triplet)
nevpt2_triplet.kernel()
triplet_energy_nevpt2 = nevpt2_triplet.e_tot

# DMRG-NEVPT2 Calculation for Quintet
print("Calculating Quintet NEVPT2 correction...")
nevpt2_quintet = nevpt2.NEVPT2(dmrg_quintet)
nevpt2_quintet.kernel()
quintet_energy_nevpt2 = nevpt2_quintet.e_tot

# Calculate NEVPT2 Energy Gaps
triplet_quintet_gap_nevpt2 = quintet_energy_nevpt2 - triplet_energy_nevpt2
print(f"Triplet NEVPT2 Energy: {triplet_energy_nevpt2:.6f} Ha")
print(f"Quintet NEVPT2 Energy: {quintet_energy_nevpt2:.6f} Ha")
print(f"Triplet-Quintet Gap (NEVPT2): {triplet_quintet_gap_nevpt2:.6f} Ha")

# Output active space orbitals to Molden format
# We use the final DMRG orbitals (dmrg_quintet.mo_coeff) as the reference
print("Exporting active space orbitals to Molden format...")
try:
    molden.write(mol, dmrg_quintet.mo_coeff, dmrg_quintet.mo_energy, 'active_space.molden')
    print("Orbitals successfully written to active_space.molden")
except Exception as e:
    print(f"Error writing Molden file: {e}")