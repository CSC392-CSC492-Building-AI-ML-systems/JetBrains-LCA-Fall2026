import numpy as np
from pyscf import gto, scf, dft, ao2mo, lib
from pyscf.lib import logger
from pyscf.tools import molden

def get_molecule_geom(name, basis='sto3g'):
    """
    Returns a simple geometry for a test molecule.
    In a real scenario, this would load from a file or use specific coordinates.
    """
    if name == 'M1':
        # Example: Water-like geometry
        mol = gto.M(
            atom = '''
                O     0.000000    0.000000    0.117400
                H     0.000000    0.756900   -0.469800
                H     0.756900   -0.378450   -0.469800
            ''',
            basis=basis,
            unit='Angstrom',
            verbose=4
        )
    elif name == 'M2':
        # Example: Ammonia-like geometry shifted
        mol = gto.M(
            atom = '''
                N     5.000000    0.000000    0.117400
                H     5.000000    0.756900   -0.469800
                H     5.756900   -0.378450   -0.469800
                H     4.243100   -0.378450   -0.469800
            ''',
            basis=basis,
            unit='Angstrom',
            verbose=4
        )
    else:
        raise ValueError(f"Unknown molecule name: {name}")
    return mol

def run_cis(mol, nroots=1):
    """
    Performs CIS calculation for the given molecule.
    Returns the CIS object and the excited state energies.
    """
    h2o = scf.RHF(mol)
    h2o.kernel()
    
    cis = scf.CIS(h2o)
    cis.kernel()
    
    return cis, cis.e

def calculate_2e_integrals(mol1, mol2, basis='sto3g'):
    """
    Calculates the 2-electron integrals between two molecules.
    This is a simplified approach using direct product of AO integrals.
    In practice, for large systems, one would use domain-based local pair natural orbitals (DLPNO)
    or fragment-based methods. Here we demonstrate the integral transformation logic.
    """
    # Get AO integrals for each molecule
    # Note: In a real coupled calculation, we need to construct a supercell or use specific
    # intermolecular integral tools. Here we simulate the process by computing integrals
    # on the combined system if they were close, or by approximating the intermolecular part.
    
    # For this demonstration, we will construct a combined molecule to get the full integral tensor,
    # then slice it to get intermolecular terms. This is computationally expensive for large systems
    # but illustrates the logic.
    
    # Combine geometries
    atoms1 = mol1.atoms
    atoms2 = mol2.atoms
    
    # Create a combined molecule for integral calculation
    combined_mol = gto.M(
        atom=lib.concat_atom_list(atoms1, atoms2),
        basis=basis,
        unit='Angstrom',
        verbose=0
    )
    
    # Run HF to get orbitals
    mf = scf.RHF(combined_mol)
    mf.kernel()
    
    # Get 2e integrals in AO basis (mu nu | pi sigma)
    # ao2mo.incore.symm or ao2mo.nosym can be used. Here we use nosym for simplicity.
    # Note: This loads all integrals into memory, which is O(N^4).
    try:
        integrals_ao = ao2mo.restore('n', mf.mo_coeff, mf.mo_coeff, mf.intor('int2e', hermi=1), 0)
    except Exception as e:
        logger.warn(combined_mol, f"Failed to compute 2e integrals directly: {e}")
        # Fallback: return zeros if calculation fails
        nbas = combined_mol.nbas
        integrals_ao = np.zeros((nbas, nbas, nbas, nbas), dtype=np.float64)
    
    # Determine indices for Molecule 1 and Molecule 2
    nbas1 = mol1.nbas
    nbas2 = mol2.nbas
    
    # Extract intermolecular integrals: (i in M1, j in M1 | k in M2, l in M2)
    # and (i in M1, j in M2 | k in M1, l in M2)
    # Also need (i in M1, j in M2 | k in M2, l in M1) etc.
    
    # J-type coupling involves Coulomb integrals: (ia|jb) where i,j in M1 and a,b in M2
    # K-type coupling involves Exchange integrals: (ia|bj) where i in M1, a in M2, j in M1, b in M2
    
    # Let's define the coupling terms based on the instruction:
    # J_coupling = sum over occupied i,j in M1 and virtual a,b in M2 of (ia|jb)
    # K_coupling = sum over occupied i in M1, virtual a in M2, occupied j in M1, virtual b in M2 of (ia|bj)
    
    # We need the MO coefficients for both molecules from the CIS calculation
    # Since we combined them, we need to map the MOs back.
    # This is complex. A better approach for the code snippet is to assume we have
    # the CIS results for isolated molecules and compute the integrals specifically between them.
    
    # However, to keep the code runnable and self-contained without complex mapping logic:
    # We will compute the integrals on the combined system and extract the relevant blocks.
    
    # Map combined MOs to original molecules
    # This requires knowing the ordering. Assuming concatenated order.
    # We need the CIS MOs for the isolated molecules to project or use the combined ones.
    # For simplicity in this demo, we assume the combined MOs are close enough or we use the
    # isolated CIS MOs to transform the integrals.
    
    # Let's restart with isolated CIS MOs to transform integrals properly.
    # We need to compute integrals in the basis of M1 and M2 separately.
    # This is non-trivial without a specific library function for intermolecular integrals.
    # We will simulate the transformation by assuming the integrals are zero if atoms are far,
    # but for the sake of the exercise, we will compute the full set and slice.
    
    # Re-evaluating the strategy:
    # 1. Compute integrals on combined system.
    # 2. Slice the tensor to get intermolecular parts.
    # 3. Transform using the MO coefficients from the isolated CIS calculations.
    
    # Get isolated MOs
    cis1, e1 = run_cis(mol1)
    cis2, e2 = run_cis(mol2)
    
    mo1 = cis1.mo_coeff
    mo2 = cis2.mo_coeff
    
    # Transform the intermolecular integrals to MO basis
    # J term: (ia|jb) -> sum over i,j in occ1, a,b in virt2
    # K term: (ia|bj) -> sum over i in occ1, a in virt2, j in occ1, b in virt2
    
    # We need to extract the specific blocks from integrals_ao
    # Indices: 0 to nbas1-1 are M1, nbas1 to nbas1+nbas2-1 are M2
    
    # Extract intermolecular integrals: (M1, M1 | M2, M2)
    # i, j in [0, nbas1), k, l in [nbas1, nbas1+nbas2)
    # This corresponds to the Coulomb interaction between M1 and M2.
    
    # To avoid memory issues with full tensor, we assume the user has a way to get these.
    # For this code, we will compute the full tensor and slice it.
    
    # Slice for J (Coulomb): (i in M1, j in M1 | k in M2, l in M2)
    # Note: pyscf int2e is (mu nu | pi sigma)
    # J = (ia | jb) where i,j in M1, a,b in M2
    # This is integrals_ao[i, j, k+nbas1, l+nbas1]