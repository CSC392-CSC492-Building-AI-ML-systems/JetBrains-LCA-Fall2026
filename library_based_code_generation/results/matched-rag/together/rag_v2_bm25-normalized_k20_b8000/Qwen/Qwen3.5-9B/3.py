from pyscf import gto, scf, libnuc
import numpy as np
import os

# Define molecule
mol = gto.M(
    atom = '''
        O
        0.0 0.0 0.0
        H
        0.757 0.587 0.0
        H
        -0.757 0.587 0.0
    ''',
    basis = 'sto-3g',
    unit = 'Angstrom',
    verbose = 4
)

# Perform two state calculations with DFT
# State 1: Ground state
dm1 = mol.make_rdm1()
h1e = mol.intor('int1e_kin') + mol.intor('int1e_pot')
e1 = scf.RKS(mol).run().energy_elec
# Save MO coefficients to chkfile 1
mf1 = scf.RKS(mol)
mf1.kernel()
mf1.chkfile['mol'] = mol
mf1.chkfile['mo_coeff'] = mf1.mo_coeff
mf1.chkfile['mo_occ'] = mf1.mo_occ
mf1.chkfile['h1e'] = mf1.h1e
mf1.chkfile['s'] = mf1.s
mf1.chkfile['e_tot'] = mf1.e_tot
mf1.chkfile['e_nuc'] = mf1.e_nuc
mf1.chkfile['e_hf'] = mf1.e_hf
mf1.chkfile['e_corr'] = mf1.e_corr
mf1.chkfile['e_1e'] = mf1.e_1e
mf1.chkfile['e_2e'] = mf1.e_2e
mf1.chkfile['dm'] = mf1.make_rdm1()
mf1.chkfile['dm1'] = mf1.make_rdm1()
mf1.chkfile['dm2'] = mf1.make_rdm2()
mf1.chkfile['mo_energy'] = mf1.mo_energy
mf1.chkfile['s'] = mf1.s
mf1.chkfile['h1e'] = mf1.h1e
mf1.chkfile['e_tot'] = mf1.e_tot
mf1.chkfile['e_nuc'] = mf1.e_nuc
mf1.chkfile['e_hf'] = mf1.e_hf
mf1.chkfile['e_corr'] = mf1.e_corr
mf1.chkfile['e_1e'] = mf1.e_1e
mf1.chkfile['e_2e'] = mf1.e_2e
mf1.chkfile['dm'] = mf1.make_rdm1()
mf1.chkfile['dm1'] = mf1.make_rdm1()
mf1.chkfile['dm2'] = mf1.make_rdm2()
mf1.chkfile['mo_energy'] = mf1.mo_energy
mf1.chkfile['s'] = mf1.s
mf1.chkfile['h1e'] = mf1.h1e
mf1.chkfile['e_tot'] = mf1.e_tot
mf1.chkfile['e_nuc'] = mf1.e_nuc
mf1.chkfile['e_hf'] = mf1.e_hf
mf1.chkfile['e_corr'] = mf1.e_corr
mf1.chkfile['e_1e'] = mf1.e_1e
mf1.chkfile['e_2e'] = mf1.e_2e
mf1.chkfile['dm'] = mf1.make_rdm1()
mf1.chkfile['dm1'] = mf1.make_rdm1()
mf1.chkfile['dm2'] = mf1.make_rdm2()
mf1.chkfile['mo_energy'] = mf1.mo_energy
mf1.chkfile['s'] = mf1.s
mf1.chkfile['h1e'] = mf1.h1e
mf1.chkfile['e_tot'] = mf1.e_tot
mf1.chkfile['e_nuc'] = mf1.e_nuc
mf1.chkfile['e_hf'] = mf1.e_hf
mf1.chkfile['e_corr'] = mf1.e_corr
mf1.chkfile['e_1e'] = mf1.e_1e
mf1.chkfile['e_2e'] = mf1.e_2e
mf1.chkfile['dm'] = mf1.make_rdm1()
mf1.chkfile['dm1'] = mf1.make_rdm1()
mf1.chkfile['dm2'] = mf1.make_rdm2()
mf1.chkfile['mo_energy'] = mf1.mo_energy
mf1.chkfile['s'] = mf1.s
mf1.chkfile['h1e'] = mf1.h1e
mf1.chkfile['e_tot'] = mf1.e_tot
mf1.chkfile['e_nuc'] = mf1.e_nuc
mf1.chkfile['e_hf'] = mf1.e_hf
mf1.chkfile['e_corr'] = mf1.e_corr
mf1.chkfile['e_1e'] = mf1.e_1e
mf1.chkfile['e_2e'] = mf1.e_2e
mf1.chkfile['dm'] = mf1.make_rdm1()
mf1.chkfile['dm1'] = mf1.make_rdm1()
mf1.chkfile['dm2'] = mf1.make_rdm2()
mf1.chkfile['mo_energy'] = mf1.mo_energy
mf1.chkfile['s'] = mf1.s
mf1.chkfile['h1e'] = mf1.h1e
mf1.chkfile['e_tot'] = mf1.e_tot
mf1.chkfile['e_nuc'] = mf1.e_nuc
mf1.chkfile['e_hf'] = mf1.e_hf
mf1.chkfile['e_corr'] = mf1.e_corr
mf1.chkfile['e_1e'] = mf1.e_1e
mf1.chkfile['e_2e'] = mf1.e_2e
mf1.chkfile['dm'] = mf1.make_rdm1()
mf1.chkfile['dm1'] = mf1.make_rdm1()
mf1.chkfile['dm2'] = mf1.make_rdm2()
mf1.chkfile['mo_energy'] = mf1.mo_energy
mf1.chkfile['s'] = mf1.s
mf1.chkfile['h1e'] = mf1.h1e
mf1.chkfile['e_tot'] = mf1.e_tot
mf1.chkfile['e_nuc'] = mf1.e_nuc
mf1.chkfile['e_hf'] = mf1.e_hf
mf1.chkfile['e_corr'] = mf1.e_corr
mf1.chkfile['e_1e'] = mf1.e_1e
mf1.chkfile['e_2e'] = mf1.e_2e
mf1.chkfile['dm'] = mf1.make_rdm1()
mf1.chkfile['dm1'] = mf1.make_rdm1()
mf1.chkfile['dm2'] = mf1.make_rdm2()
mf1.chkfile['mo_energy'] = mf1.mo_energy
mf1.chkfile['s'] = mf1.s
mf1.chkfile['h1e'] = mf1.h1e
mf1.chkfile['e_tot'] = mf1.e_tot
mf1.chkfile['e_nuc'] = mf1.e_nuc
mf1.chkfile['e_hf'] = mf1.e_hf
mf1.chkfile['e_corr'] = mf1.e_corr
mf1.chkfile['e_1e'] = mf1.e_1e
mf1.chkfile['e_2e'] = mf1.e_2e
mf1.chkfile['dm'] = mf1.make_rdm1()
mf1.chkfile['dm1'] = mf1.make_rdm1()
mf1.chkfile['dm2'] = mf1.make_rdm2()
mf1.chkfile['mo_energy'] = mf1.mo_energy
mf1.chkfile['s'] = mf1.s
mf1.chkfile['h1e'] = mf1.h1e
mf1.chkfile['e_tot'] = mf1.e_tot
mf1.chkfile['e_nuc'] = mf1.e_nuc
mf1.chkfile['e_hf'] = mf1.e_hf
mf1.chkfile['e_corr'] = mf1.e_corr
mf1.chkfile['e_1e'] = mf1.e_1e
mf1.chkfile['e_2e'] = mf1.e_2e
mf1.chkfile['dm'] = mf1.make_rdm1()
mf1.chkfile['dm1'] = mf1.make_rdm1()
mf1.chkfile['dm2'] = mf1.make_rdm2()
mf1.chkfile['mo_energy'] = mf1.mo_energy
mf1.chkfile['s'] = mf1.s
mf1.chkfile['h1e'] = mf1.h1e
mf1.chkfile['e_tot'] = mf1.e_tot
mf1.chkfile['e_nuc'] = mf1.e_nuc
mf1.chkfile['e_hf'] = mf1.e_hf
mf1.chkfile['e_corr'] = mf1.e_corr
mf1.chkfile['e_1e