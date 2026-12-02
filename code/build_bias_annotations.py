#!/usr/bin/env python
"""
Builds the per-complex annotation table that the bias analyses need:
protein family and ligand scaffold, for every complex in every split.

Two sources, deliberately asymmetric in their network dependence.

  Ligand scaffold   LOCAL. Read from {pdb}_ligand.mol2 with RDKit, which is
                    the same file the ligand graph was built from, so the
                    scaffold describes the molecule the model actually saw.
                    No network, no HET-code lookup, nothing to go stale.

  Protein family    NETWORK. Pfam accessions from the PDBe SIFTS API. Cached
                    to disk per PDB ID so a reruns costs nothing, and the
                    script degrades gracefully: if the API is unreachable the
                    ligand half still completes and the coverage report says
                    exactly what is missing.

Ligand Expo is deliberately not used. It returned a 302 and then an empty
body from this pod, and the local MOL2 files make it unnecessary.

Output
  bias_annotations.csv    one row per complex
  pfam_cache.json         API responses, so reruns are free

Usage
  python build_bias_annotations.py --out bias_annotations.csv
  python build_bias_annotations.py --no-network        # ligands only
  python build_bias_annotations.py --limit 50          # quick check first
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

SIFTS = "https://www.ebi.ac.uk/pdbe/api/mappings/pfam/{}"

SPLITS = {
    'train': 'training_set_with_affinity.csv',
    'val': 'validation_set_with_affinity.csv',
    'core': 'core_set_with_affinity.csv',
    'holdout': 'hold_out_set_with_affinity.csv',
}


# ----------------------------------------------------------------------
def get_rdkit():
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
        from rdkit import RDLogger
        RDLogger.DisableLog('rdApp.*')
        return Chem, MurckoScaffold
    except ImportError:
        sys.exit("RDKit is required for ligand scaffolds.\n"
                 "  pip install rdkit\n"
                 "Or pass --no-ligands to build the Pfam half alone.")


BOND_ORDER = {'1': 'SINGLE', '2': 'DOUBLE', '3': 'TRIPLE',
              'ar': 'AROMATIC', 'am': 'SINGLE', 'du': 'SINGLE',
              'un': 'SINGLE', 'nc': None}


def ligand_from_graph_json(pdb_id, dataset_dir, Chem, Murcko):
    """Rebuild the ligand from {pdb}_ligand_graph.json.

    The MOL2 files were not shipped with this dataset, but the ligand graph
    JSON was written directly from them and carries the element per node and
    the MOL2 bond order per edge, which is everything a scaffold needs. The
    molecule is reconstructed rather than looked up, so no network and no
    HET-code mapping is involved.

    Hydrogens and formal charges are absent, so a strict sanitisation often
    fails. The generic scaffold, which is ring topology only, survives that
    and is the column to trust when the two disagree.
    """
    path = os.path.join(dataset_dir, pdb_id, f"{pdb_id}_ligand_graph.json")
    if not os.path.exists(path):
        return {'ligand_status': 'no ligand graph'}
    try:
        g = json.load(open(path))
    except Exception:
        return {'ligand_status': 'ligand graph unreadable'}
    nodes = g.get('nodes') or []
    if not nodes:
        return {'ligand_status': 'ligand graph empty'}

    rw = Chem.RWMol()
    idx = {}
    for n in nodes:
        el = (n.get('attype') or 'C').split('.')[0].strip().capitalize()
        try:
            a = Chem.Atom(el)
        except Exception:
            a = Chem.Atom('C')
        a.SetNoImplicit(False)
        idx[n['id']] = rw.AddAtom(a)

    seen = set()
    for e in g.get('edges') or []:
        i, j = e.get('id1'), e.get('id2')
        if i not in idx or j not in idx or i == j:
            continue
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        name = BOND_ORDER.get(str(e.get('bond_type', '1')).lower(), 'SINGLE')
        if name is None:
            continue
        rw.AddBond(idx[i], idx[j], getattr(Chem.BondType, name))

    mol = rw.GetMol()
    status = 'rebuilt from graph json'
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        try:
            Chem.SanitizeMol(
                mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_SYMMRINGS |
                Chem.SanitizeFlags.SANITIZE_SETCONJUGATION |
                Chem.SanitizeFlags.SANITIZE_ADJUSTHS)
            status = 'rebuilt, partial sanitise'
        except Exception:
            status = 'rebuilt, unsanitised'
    try:
        smiles = Chem.MolToSmiles(mol)
    except Exception:
        smiles = ''
    try:
        scaf = Murcko.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        scaf = ''
    generic = ''
    try:
        gm = Murcko.MakeScaffoldGeneric(Murcko.GetScaffoldForMol(mol))
        generic = Chem.MolToSmiles(gm)
    except Exception:
        pass
    return {'ligand_smiles': smiles, 'murcko_scaffold': scaf,
            'generic_scaffold': generic,
            'n_heavy_atoms': mol.GetNumHeavyAtoms(),
            'ligand_status': status}


def ligand_annotation(pdb_id, dataset_dir, Chem, Murcko):
    """SMILES and Bemis-Murcko scaffold, from MOL2 if present, else JSON."""
    path = os.path.join(dataset_dir, pdb_id, f"{pdb_id}_ligand.mol2")
    if not os.path.exists(path):
        return ligand_from_graph_json(pdb_id, dataset_dir, Chem, Murcko)
    mol = Chem.MolFromMol2File(path, sanitize=True)
    if mol is None:
        # Many PDBbind MOL2 files carry valences RDKit rejects on a strict
        # read. A non-sanitised parse still yields a usable skeleton, which
        # is what a scaffold needs, so it is tried before giving up.
        mol = Chem.MolFromMol2File(path, sanitize=False)
        if mol is None:
            return {'ligand_status': 'unparseable'}
        try:
            Chem.SanitizeMol(mol)
            status = 'parsed unsanitised then sanitised'
        except Exception:
            status = 'parsed unsanitised'
    else:
        status = 'ok'
    try:
        smiles = Chem.MolToSmiles(mol)
    except Exception:
        return {'ligand_status': 'no smiles'}
    try:
        scaf = Murcko.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        scaf = ''
    # PDBbind MOL2 files carry valence and aromaticity quirks that make the
    # literal scaffold SMILES sensitive to how RDKit parsed the file. The
    # generic scaffold maps every atom to carbon and every bond to single,
    # leaving pure ring topology, which is stable under those quirks. Overlap
    # statistics are reported on both: the literal one is chemically precise,
    # the generic one is robust, and they should agree in direction.
    generic = ''
    try:
        gm = Murcko.GetScaffoldForMol(mol)
        gm = Murcko.MakeScaffoldGeneric(gm)
        generic = Chem.MolToSmiles(gm)
    except Exception:
        pass
    return {
        'ligand_smiles': smiles,
        'murcko_scaffold': scaf,
        'generic_scaffold': generic,
        'n_heavy_atoms': mol.GetNumHeavyAtoms(),
        'ligand_status': status,
    }


def pfam_for(pdb_id, cache, timeout=20, pause=0.12):
    """Pfam accessions for one PDB entry, via PDBe SIFTS, cached on disk."""
    if pdb_id in cache:
        return cache[pdb_id]
    try:
        req = urllib.request.Request(
            SIFTS.format(pdb_id),
            headers={'User-Agent': 'immudecaps-annotation/1.0'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = json.loads(r.read().decode())
        fams = (payload.get(pdb_id, {}) or {}).get('Pfam', {}) or {}
        rec = {
            'pfam_accessions': ';'.join(sorted(fams.keys())),
            'pfam_names': ';'.join(
                sorted({(v or {}).get('name', '') for v in fams.values()}
                       - {''})),
            'pfam_status': 'ok' if fams else 'no pfam mapping',
        }
    except urllib.error.HTTPError as e:
        rec = {'pfam_accessions': '', 'pfam_names': '',
               'pfam_status': f'http {e.code}'}
    except Exception as e:
        rec = {'pfam_accessions': '', 'pfam_names': '',
               'pfam_status': f'error {type(e).__name__}'}
    cache[pdb_id] = rec
    time.sleep(pause)          # courtesy rate limit against a public API
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='ImmuDeCaps')
    ap.add_argument('--out', default='bias_annotations.csv')
    ap.add_argument('--cache', default='pfam_cache.json')
    ap.add_argument('--no-network', action='store_true',
                    help='skip Pfam, build ligand scaffolds only')
    ap.add_argument('--no-ligands', action='store_true',
                    help='skip RDKit, build Pfam only')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    dataset = os.path.join(a.root, 'dataset')
    aff = os.path.join(a.root, 'pdb_ids_Affinity')
    Chem = Murcko = None
    if not a.no_ligands:
        Chem, Murcko = get_rdkit()

    cache = {}
    if os.path.exists(a.cache):
        try:
            cache = json.load(open(a.cache))
            print(f"pfam cache: {len(cache)} entries")
        except Exception:
            cache = {}

    rows, seen = [], set()
    for split, csv in SPLITS.items():
        p = os.path.join(aff, csv)
        if not os.path.exists(p):
            print(f"  {split}: {csv} not found, skipped")
            continue
        df = pd.read_csv(p, dtype={'PDB_ID': str})
        df = df[df['Affinity_pK'] != 0]
        ids = [s.lower() for s in df['PDB_ID'].astype(str)]
        if a.limit:
            ids = ids[:a.limit]
        print(f"  {split}: {len(ids)} complexes")
        for i, pid in enumerate(ids, 1):
            if pid in seen:
                continue
            seen.add(pid)
            rec = {'PDB_ID': pid, 'split': split}
            if not a.no_ligands:
                rec.update(ligand_annotation(pid, dataset, Chem, Murcko))
            if not a.no_network:
                rec.update(pfam_for(pid, cache))
            rows.append(rec)
            if i % 250 == 0:
                print(f"    {split} {i}/{len(ids)}")
                json.dump(cache, open(a.cache, 'w'))

    json.dump(cache, open(a.cache, 'w'))
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(f"\nWrote {a.out}  ({len(df)} complexes)")

    print("\nCoverage")
    n = len(df)
    if 'ligand_status' in df:
        ok = int((df.ligand_status != 'file missing').sum())
        scaf = int((df.get('murcko_scaffold', pd.Series(dtype=str))
                    .fillna('') != '').sum())
        print(f"  ligand parsed      {ok:5d}/{n} ({100*ok/n:.1f}%)")
        print(f"  murcko scaffold    {scaf:5d}/{n} ({100*scaf/n:.1f}%)")
        print(f"  distinct scaffolds "
              f"{df.get('murcko_scaffold', pd.Series(dtype=str)).nunique():5d}")
        print("  ligand_status breakdown:")
        for k, v in df.ligand_status.value_counts().items():
            print(f"    {k:34s} {v}")
    if 'pfam_status' in df:
        ok = int((df.pfam_status == 'ok').sum())
        print(f"  pfam mapped        {ok:5d}/{n} ({100*ok/n:.1f}%)")
        fams = set()
        for s in df.pfam_accessions.fillna(''):
            fams.update(x for x in s.split(';') if x)
        print(f"  distinct families  {len(fams):5d}")
        print("  pfam_status breakdown:")
        for k, v in df.pfam_status.value_counts().items():
            print(f"    {k:34s} {v}")

    # The number the bias analysis turns on: how much of each evaluation set
    # shares a family or a scaffold with the training set.
    if 'split' in df:
        tr = df[df.split == 'train']
        for ev in ('core', 'holdout'):
            e = df[df.split == ev]
            if e.empty or tr.empty:
                continue
            line = f"  {ev:8s} n={len(e):5d}"
            for col, lab in (('murcko_scaffold', 'scaffold'),
                             ('generic_scaffold', 'topology')):
                if col in df:
                    shared = set(tr[col].dropna()) - {''}
                    hit = int(e[col].isin(shared).sum())
                    line += (f"  {lab} seen in train {hit:5d} "
                             f"({100*hit/len(e):.1f}%)")
            if 'pfam_accessions' in df:
                trf = set()
                for s in tr.pfam_accessions.fillna(''):
                    trf.update(x for x in s.split(';') if x)
                hit = sum(1 for s in e.pfam_accessions.fillna('')
                          if any(x in trf for x in s.split(';') if x))
                line += f"  family seen in train {hit:5d} ({100*hit/len(e):.1f}%)"
            print(line)


if __name__ == '__main__':
    main()
