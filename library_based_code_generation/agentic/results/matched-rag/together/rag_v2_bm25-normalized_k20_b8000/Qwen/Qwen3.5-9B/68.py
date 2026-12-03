from pyscf import gto, scf, dft, ao2mo, lib
from pyscf.agf2 import agf2
import numpy as np

# Define molecule
mol = gto.M(
    atom = '''
        O
        0 0 0
        H
        0 0 0.757
        H
        0.757 0 0
    ''',
    basis = 'sto-3g',
    unit = 'Angstrom',
    verbose = 4
)

# Define auxiliary basis for density fitting
df_basis = 'df-svp'
mol_df = mol.copy()
mol_df.add_cholesky_basis(df_basis)

# Run RHF calculation
mf = scf.RHF(mol)
mf.with_df = mol_df
mf.conv_tol = 1e-8
mf.kernel()

# Perform AGF2 calculation
agf = agf2.AGF2(mf)
agf.conv_tol = 1e-6
agf.kernel()

# Print first three ionization potentials and electron affinities
e_ion = agf.e_ion
e_aff = agf.e_aff
print("First three ionization potentials:", e_ion[:3])
print("First three electron affinities:", e_aff[:3])

# Calculate MO-basis density matrix
dm = agf.make_dm()
dm_mo = agf.mo_coeff.T @ dm @ agf.mo_coeff

# Calculate dipole moments
# Get nuclear dipole moment
nuc_dip = mol.nucprop('dip')

# Transform dipole integrals to MO basis
# Get dipole integrals in AO basis
dip_int = mol.intor_symmetric('dip')
# Transform to MO basis
dip_mo = agf.mo_coeff.T @ dip_int @ agf.mo_coeff

# Calculate electronic dipole moment
elec_dip = np.einsum('ij,ij->', dm_mo, dip_mo)

# Total dipole moment
total_dip = elec_dip + nuc_dip

print("Calculated dipole moment:", total_dip)