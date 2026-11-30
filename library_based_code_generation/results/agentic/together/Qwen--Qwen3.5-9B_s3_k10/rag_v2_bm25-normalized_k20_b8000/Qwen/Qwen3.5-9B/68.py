from pyscf import gto, scf, df, agf2
import numpy as np

mol = gto.M(
    atom = '''
        O
        0.0 0.0 0.0
        H
        0.757 0.0 -0.587
        H
        -0.757 0.0 -0.587
    ''',
    basis = 'sto-3g',
    unit = 'Angstrom',
    verbose = 4
)

mf = scf.RHF(mol)
mf = df.DensityFitting(mf)
mf.kernel()

agf2_obj = agf2.AGF2(mf)
agf2_obj.conv_tol = 1e-8
agf2_obj.aux_basis = 'dzvp'
agf2_obj.kernel()

print("Ionization Potentials:", agf2_obj.ionization_potentials[:3])
print("Electron Affinities:", agf2_obj.electron_affinities[:3])

dm = agf2_obj.make_rdm1()
dip_mol = mol.intor_symmetric('GtoAto', hermi=1)
dip_mo = np.einsum('pq,qr->pr', dip_mol, agf2_obj.mo_coeff)
dip_nuc = np.einsum('pq,qr->pr', mol.intor_symmetric('R', hermi=1), agf2_obj.mo_coeff)
dip_total = dip_mo + dip_nuc
print("Dipole Moment:", dip_total)