import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, NeighborSearch
import os, warnings
warnings.filterwarnings('ignore')

import config

PDB_FOLDER = config.PDB_DIR
INPUT_CSV = config.INPUT_CSV
OUTPUT_CSV = os.path.join(config.DATA_ROOT, 'features_v3.csv')

AA_ONE_TO_THREE = {
    'A': 'ALA', 'C': 'CYS', 'D': 'ASP', 'E': 'GLU', 'F': 'PHE',
    'G': 'GLY', 'H': 'HIS', 'I': 'ILE', 'K': 'LYS', 'L': 'LEU',
    'M': 'MET', 'N': 'ASN', 'P': 'PRO', 'Q': 'GLN', 'R': 'ARG',
    'S': 'SER', 'T': 'THR', 'V': 'VAL', 'W': 'TRP', 'Y': 'TYR'
}
AA_THREE_TO_ONE = {v: k for k, v in AA_ONE_TO_THREE.items()}
AA_TYPES = list('ACDEFGHIKLMNPQRSTVWY')
AA_CHARGE = {'A':0,'C':0,'D':-1,'E':-1,'F':0,'G':0,'H':0.5,'I':0,'K':1,'L':0,
             'M':0,'N':0,'P':0,'Q':0,'R':1,'S':0,'T':0,'V':0,'W':0,'Y':0}
AA_HYDRO = {'A':1.8,'C':2.5,'D':-3.5,'E':-3.5,'F':2.8,'G':-0.4,'H':-3.2,
            'I':4.5,'K':-3.9,'L':3.8,'M':1.9,'N':-3.5,'P':-1.6,'Q':-3.5,
            'R':-4.5,'S':-0.8,'T':-0.7,'V':4.2,'W':-0.9,'Y':-1.3}
_hmin, _hmax = min(AA_HYDRO.values()), max(AA_HYDRO.values())
AA_HYDRO_N = {k: (v-_hmin)/(_hmax-_hmin) for k,v in AA_HYDRO.items()}
AA_MW = {'A':89,'C':121,'D':133,'E':147,'F':165,'G':75,'H':155,'I':131,
          'K':146,'L':131,'M':149,'N':132,'P':115,'Q':146,'R':174,
          'S':105,'T':119,'V':117,'W':204,'Y':181}
AA_POLAR = {'D','E','N','Q','S','T','H','K','R','Y','C'}
AA_CHARGED_POS = {'K','R','H'}
AA_CHARGED_NEG = {'D','E'}
AA_AROMATIC = {'F','W','Y'}
AA_SMALL = {'A','C','G','P','S','T','V'}
AA_LARGE = {'F','I','K','L','M','R','W','Y'}
AA_HBOND_DONOR = {'N','Q','S','T','Y','W','R','K','H'}
AA_HBOND_ACCEPTOR = {'D','E','N','Q','S','T','Y'}

def get_one(r):
    return AA_THREE_TO_ONE.get(r.get_resname(), 'X')

def get_heavy(r):
    return [a for a in r.get_atoms() if a.element != 'H']

def compute_features_v3(chain_a, chain_b, input_id, input_df):
    features = {}
    res_a = [r for r in chain_a.get_residues() if r.id[0]==' ']
    res_b = [r for r in chain_b.get_residues() if r.id[0]==' ']

    atoms_a, atoms_b = [], []
    a2r_a, a2r_b = {}, {}
    for r in res_a:
        for a in get_heavy(r):
            atoms_a.append(a); a2r_a[id(a)] = r
    for r in res_b:
        for a in get_heavy(r):
            atoms_b.append(a); a2r_b[id(a)] = r

    coords_a = np.array([a.get_vector().get_array() for a in atoms_a]) if atoms_a else np.empty((0,3))
    coords_b = np.array([a.get_vector().get_array() for a in atoms_b]) if atoms_b else np.empty((0,3))

    ns_a = NeighborSearch(atoms_a)

    # =============================================
    # A. RAW SEQUENCE FEATURES (from input CSV)
    # =============================================
    row = input_df[input_df['ID'] == input_id]
    if len(row) > 0:
        wt_seq = str(row.iloc[0]['WT'])
        mut_seq = str(row.iloc[0]['Mut'])
        features['seq_len'] = len(wt_seq)
        features['n_mutations'] = sum(1 for a,b in zip(wt_seq, mut_seq) if a!=b)

        # Mutation position info
        mut_positions = [i for i,(a,b) in enumerate(zip(wt_seq, mut_seq)) if a!=b]
        features['mut_positions_mean'] = np.mean(mut_positions) if mut_positions else 0
        features['mut_positions_std'] = np.std(mut_positions) if len(mut_positions)>1 else 0

        # WT vs MUT physicochemical change at mutation positions
        for mp in mut_positions[:3]:
            if mp < len(wt_seq) and mp < len(mut_seq):
                wt_aa = wt_seq[mp]
                mut_aa = mut_seq[mp]
                features[f'mut_pos{mp}_hydro_change'] = AA_HYDRO_N.get(mut_aa,0.5) - AA_HYDRO_N.get(wt_aa,0.5)
                features[f'mut_pos{mp}_charge_change'] = AA_CHARGE.get(mut_aa,0) - AA_CHARGE.get(wt_aa,0)
                features[f'mut_pos{mp}_mw_change'] = (AA_MW.get(mut_aa,110) - AA_MW.get(wt_aa,110)) / 100.0

        # WT sequence features
        for i, aa in enumerate(wt_seq[:10]):
            features[f'wt_pos{i}_charge'] = AA_CHARGE.get(aa, 0)
            features[f'wt_pos{i}_hydro'] = AA_HYDRO_N.get(aa, 0.5)
            features[f'wt_pos{i}_mw'] = AA_MW.get(aa, 110)

        # MUT sequence features
        for i, aa in enumerate(mut_seq[:10]):
            features[f'mut_pos{i}_charge'] = AA_CHARGE.get(aa, 0)
            features[f'mut_pos{i}_hydro'] = AA_HYDRO_N.get(aa, 0.5)
            features[f'mut_pos{i}_mw'] = AA_MW.get(aa, 110)
            for aa_t in AA_TYPES:
                features[f'mut_pos{i}_{aa_t}'] = 1 if aa == aa_t else 0

        # Sequence difference features
        features['seq_charge_diff'] = sum(AA_CHARGE.get(m,0) for m in mut_seq) - sum(AA_CHARGE.get(w,0) for w in wt_seq)
        features['seq_hydro_diff'] = sum(AA_HYDRO_N.get(m,0.5) for m in mut_seq) - sum(AA_HYDRO_N.get(w,0.5) for w in wt_seq)
        features['seq_mw_diff'] = sum(AA_MW.get(m,110) for m in mut_seq) - sum(AA_MW.get(w,110) for w in wt_seq)
    else:
        for k in range(10):
            for feat in ['charge','hydro','mw']:
                features[f'wt_pos{k}_{feat}'] = 0
                features[f'mut_pos{k}_{feat}'] = 0
            for aa_t in AA_TYPES:
                features[f'mut_pos{k}_{aa_t}'] = 0
        features['seq_len'] = 0
        features['n_mutations'] = 0
        features['mut_positions_mean'] = 0
        features['mut_positions_std'] = 0
        features['seq_charge_diff'] = 0
        features['seq_hydro_diff'] = 0
        features['seq_mw_diff'] = 0

    # =============================================
    # B. 3D STRUCTURAL INTERACTION FEATURES
    # =============================================
    pep_seq = [get_one(r) for r in res_b]

    # Per-position contact features
    for i, pep_res in enumerate(res_b[:10]):
        pep_atoms = get_heavy(pep_res)
        if not pep_atoms:
            continue
        ns_pep = NeighborSearch(pep_atoms)

        # Contacts with different MHC residue types
        contact_by_type = {aa: 0 for aa in AA_TYPES}
        all_dists = []
        for atom_a in atoms_a:
            nearby = ns_pep.search(atom_a.get_vector().get_array(), 8.0, level='A')
            if nearby:
                aa_a = get_one(a2r_a[id(atom_a)])
                if aa_a in contact_by_type:
                    contact_by_type[aa_a] += 1
                d = min(atom_a - pa for pa in nearby)
                all_dists.append(d)

        for aa in AA_TYPES:
            features[f'str_pos{i+1}_mhc_{aa}'] = contact_by_type[aa]

        if all_dists:
            features[f'str_pos{i+1}_min_dist'] = min(all_dists)
            features[f'str_pos{i+1}_mean_dist'] = np.mean(all_dists)
            features[f'str_pos{i+1}_n_contacts'] = len(all_dists)
        else:
            features[f'str_pos{i+1}_min_dist'] = 10.0
            features[f'str_pos{i+1}_mean_dist'] = 10.0
            features[f'str_pos{i+1}_n_contacts'] = 0

        # H-bonds at this position
        n_hb = 0
        for atom_b in pep_atoms:
            nearby = ns_a.search(atom_b.get_vector().get_array(), 3.5, level='A')
            for atom_a in nearby:
                ra = get_one(a2r_a[id(atom_a)])
                rb = get_one(pep_res)
                if (ra in AA_HBOND_DONOR and rb in AA_HBOND_ACCEPTOR) or \
                   (ra in AA_HBOND_ACCEPTOR and rb in AA_HBOND_DONOR):
                    n_hb += 1
        features[f'str_pos{i+1}_hbonds'] = n_hb

    # =============================================
    # C. GLOBAL 3D FEATURES
    # =============================================
    if len(coords_a) > 0 and len(coords_b) > 0:
        from scipy.spatial.distance import cdist
        dm = cdist(coords_a, coords_b)
        for co in [3.0, 4.0, 5.0, 6.0, 8.0]:
            features[f'g3d_contacts_{int(co*10)}'] = int((dm < co).sum())

        mask = dm < 8.0
        if mask.any():
            dvals = dm[mask]
            features['g3d_min_dist'] = dvals.min()
            features['g3d_mean_dist'] = dvals.mean()
            features['g3d_std_dist'] = dvals.std()
            features['g3d_median_dist'] = np.median(dvals)
        else:
            for k in ['g3d_min_dist','g3d_mean_dist','g3d_std_dist','g3d_median_dist']:
                features[k] = 0

        com_a = coords_a.mean(axis=0)
        com_b = coords_b.mean(axis=0)
        features['g3d_com_dist'] = np.linalg.norm(com_a - com_b)

        # Energy
        features['g3d_energy_attract'] = np.sum(1.0/(dvals**6)) if mask.any() else 0
        features['g3d_energy_repel'] = np.sum(1.0/(dvals**12)) if mask.any() else 0

        # Coulomb
        coulomb = 0
        for atom_b in atoms_b:
            ch_b = AA_CHARGE.get(get_one(a2r_b[id(atom_b)]), 0)
            if ch_b == 0: continue
            nearby = ns_a.search(atom_b.get_vector().get_array(), 8.0, level='A')
            for atom_a in nearby:
                ch_a = AA_CHARGE.get(get_one(a2r_a[id(atom_a)]), 0)
                if ch_a == 0: continue
                d = atom_a - atom_b
                if d > 0: coulomb += ch_a * ch_b / d
        features['g3d_coulomb'] = coulomb

        # H-bonds and salt bridges (global)
        n_hb = 0; n_salt = 0; n_hydro = 0
        for atom_b in atoms_b:
            rb = get_one(a2r_b[id(atom_b)])
            nearby = ns_a.search(atom_b.get_vector().get_array(), 5.0, level='A')
            for atom_a in nearby:
                ra = get_one(a2r_a[id(atom_a)])
                d = atom_a - atom_b
                if d < 3.5:
                    if (ra in AA_HBOND_DONOR and rb in AA_HBOND_ACCEPTOR) or \
                       (ra in AA_HBOND_ACCEPTOR and rb in AA_HBOND_DONOR):
                        n_hb += 1
                if d < 4.0:
                    if (ra in AA_CHARGED_POS and rb in AA_CHARGED_NEG) or \
                       (ra in AA_CHARGED_NEG and rb in AA_CHARGED_POS):
                        n_salt += 1
                if AA_HYDRO_N.get(ra,0) > 0.6 and AA_HYDRO_N.get(rb,0) > 0.6:
                    n_hydro += 1
        features['g3d_hbonds'] = n_hb
        features['g3d_salt'] = n_salt
        features['g3d_hydro'] = n_hydro
    else:
        for k in ['g3d_contacts_30','g3d_contacts_40','g3d_contacts_50','g3d_contacts_60','g3d_contacts_80',
                   'g3d_min_dist','g3d_mean_dist','g3d_std_dist','g3d_median_dist','g3d_com_dist',
                   'g3d_energy_attract','g3d_energy_repel','g3d_coulomb',
                   'g3d_hbonds','g3d_salt','g3d_hydro']:
            features[k] = 0

    # Pocket shape
    if len(atoms_a) > 0 and len(atoms_b) > 0:
        pocket_coords = []
        for atom_b in atoms_b:
            nearby = ns_a.search(atom_b.get_vector().get_array(), 8.0, level='A')
            for atom_a in nearby:
                pocket_coords.append(atom_a.get_vector().get_array())
        if pocket_coords:
            pc = np.array(pocket_coords)
            features['pocket_vol'] = np.prod(pc.max(0)-pc.min(0))
            features['pocket_rg'] = np.sqrt(np.mean(np.sum((pc-pc.mean(0))**2, axis=1)))
            features['pocket_span'] = max(pc.max(0)-pc.min(0))
        else:
            features['pocket_vol'] = 0; features['pocket_rg'] = 0; features['pocket_span'] = 0
    else:
        features['pocket_vol'] = 0; features['pocket_rg'] = 0; features['pocket_span'] = 0

    # Peptide backbone geometry
    if len(res_b) >= 2:
        bb = []
        for r in res_b:
            for an in ['N','CA','C']:
                if an in r:
                    bb.append(r[an].get_vector().get_array())
        if bb:
            bb = np.array(bb)
            features['pep_bb_len'] = np.linalg.norm(bb[-1]-bb[0])
            features['pep_bb_span'] = np.prod(bb.max(0)-bb.min(0))
        else:
            features['pep_bb_len'] = 0; features['pep_bb_span'] = 0
    else:
        features['pep_bb_len'] = 0; features['pep_bb_span'] = 0

    features['pep_n_res'] = len(res_b)
    features['mhc_n_res'] = len(res_a)

    return features


def main():
    parser = PDBParser(QUIET=True)
    input_df = pd.read_csv(INPUT_CSV)
    input_ids = set(input_df['ID'].tolist())

    files = sorted([f for f in os.listdir(PDB_FOLDER) if f.endswith('.pdb')])
    print(f'Processing {len(files)} PDB files...')

    all_features = []
    labels = []
    ids = []

    for i, f in enumerate(files):
        if (i+1) % 200 == 0:
            print(f'  {i+1}/{len(files)}...')

        base = f.replace('.pdb', '')
        parts = f.split('_')
        input_id = '_'.join(parts[:2])  # e.g., ID_0

        if input_id not in input_ids:
            continue

        try:
            structure = parser.get_structure(f, os.path.join(PDB_FOLDER, f))
            model = structure[0]
            feats = compute_features_v3(model['A'], model['B'], input_id, input_df)
            all_features.append(feats)
            labels.append(1 if '_mut_' in f else 0)
            ids.append(base)
        except Exception as e:
            print(f'  Error: {f}: {e}')

    df = pd.DataFrame(all_features)
    df.insert(0, 'ID', ids)
    df.insert(1, 'label', labels)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f'\nFeatures saved: {OUTPUT_CSV}')
    print(f'Shape: {df.shape}')
    print(f'Labels: {df["label"].value_counts().to_dict()}')

if __name__ == '__main__':
    main()
