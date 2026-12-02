"""
Graph construction from PDB structures and MOL2 ligands.

Exported verbatim from the PDB_json_files notebook used to build the
graph JSON files. Cell boundaries are kept as comments so the export
can be checked against the notebook line by line.
"""

# ---- notebook cell 1 ----
import os
import json
import math
from pathlib import Path

DATASET_DIR = Path(
    r"C:\Users\sakha\OneDrive\Desktop\Capsule_Network_Review\CapsuleNetwork-main\CapsuleNetwork-main\DataSets\ImmuDeCaps\dataset"
)

INTERACTION_DISTANCE_CUTOFF = 5.0  # Angstrom


def parse_pdb_atoms(pdb_path, origin):
    atoms = []

    if not pdb_path.exists():
        return atoms

    with open(pdb_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                try:
                    atom_id = len(atoms)
                    atom_name = line[12:16].strip()
                    residue_name = line[17:20].strip()
                    chain_id = line[21].strip()
                    residue_id = line[22:26].strip()
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    element = line[76:78].strip()

                    if not element:
                        element = "".join([c for c in atom_name if c.isalpha()])[:2].strip()

                    atoms.append({
                        "id": atom_id,
                        "attype": element,
                        "atom_name": atom_name,
                        "residue_name": residue_name,
                        "chain_id": chain_id,
                        "residue_id": residue_id,
                        "x": x,
                        "y": y,
                        "z": z,
                        "origin": origin
                    })
                except Exception:
                    continue

    return atoms


def parse_mol2_atoms_and_bonds(mol2_path):
    atoms = []
    bonds = []

    if not mol2_path.exists():
        return atoms, bonds

    section = None

    with open(mol2_path, "r", errors="ignore") as f:
        for line in f:
            line = line.strip()

            if line.startswith("@<TRIPOS>ATOM"):
                section = "ATOM"
                continue
            elif line.startswith("@<TRIPOS>BOND"):
                section = "BOND"
                continue
            elif line.startswith("@<TRIPOS>"):
                section = None
                continue

            if section == "ATOM" and line:
                parts = line.split()
                if len(parts) >= 6:
                    try:
                        mol2_id = int(parts[0])
                        atom_name = parts[1]
                        x = float(parts[2])
                        y = float(parts[3])
                        z = float(parts[4])
                        atom_type = parts[5].split(".")[0]

                        atoms.append({
                            "id": len(atoms),
                            "mol2_id": mol2_id,
                            "attype": atom_type,
                            "atom_name": atom_name,
                            "x": x,
                            "y": y,
                            "z": z,
                            "origin": "L"
                        })
                    except Exception:
                        continue

            elif section == "BOND" and line:
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        src = int(parts[1]) - 1
                        dst = int(parts[2]) - 1
                        bond_type = parts[3]

                        if src >= 0 and dst >= 0:
                            bonds.append({
                                "id1": src,
                                "id2": dst,
                                "bond_type": bond_type
                            })
                    except Exception:
                        continue

    return atoms, bonds


def distance(a, b):
    return math.sqrt(
        (a["x"] - b["x"]) ** 2 +
        (a["y"] - b["y"]) ** 2 +
        (a["z"] - b["z"]) ** 2
    )


def make_protein_graph(protein_atoms):
    nodes = []
    edges = []

    for i, atom in enumerate(protein_atoms):
        atom = dict(atom)
        atom["id"] = i
        nodes.append(atom)

    # Simple proximity edges within protein/pocket atoms
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            d = distance(nodes[i], nodes[j])
            if d <= 4.5:
                edges.append({
                    "id1": i,
                    "id2": j,
                    "distance": d,
                    "edge_type": "intra_protein"
                })

    return {"nodes": nodes, "edges": edges}


def make_ligand_graph(ligand_atoms, ligand_bonds):
    nodes = []

    for i, atom in enumerate(ligand_atoms):
        atom = dict(atom)
        atom["id"] = i
        nodes.append(atom)

    edges = []
    for bond in ligand_bonds:
        if bond["id1"] < len(nodes) and bond["id2"] < len(nodes):
            d = distance(nodes[bond["id1"]], nodes[bond["id2"]])
            edges.append({
                "id1": bond["id1"],
                "id2": bond["id2"],
                "distance": d,
                "bond_type": bond.get("bond_type", "unknown"),
                "edge_type": "intra_ligand"
            })

    return {"nodes": nodes, "edges": edges}


def make_interaction_graph(protein_atoms, ligand_atoms):
    nodes = []
    edges = []

    for i, atom in enumerate(protein_atoms):
        atom = dict(atom)
        atom["id"] = len(nodes)
        atom["origin"] = "P"
        nodes.append(atom)

    ligand_offset = len(nodes)

    for atom in ligand_atoms:
        atom = dict(atom)
        atom["id"] = len(nodes)
        atom["origin"] = "L"
        nodes.append(atom)

    # Intermolecular protein-ligand contact edges
    for i, p_atom in enumerate(protein_atoms):
        for j, l_atom in enumerate(ligand_atoms):
            d = distance(p_atom, l_atom)
            if d <= INTERACTION_DISTANCE_CUTOFF:
                edges.append({
                    "id1": i,
                    "id2": ligand_offset + j,
                    "distance": d,
                    "edge_type": "inter_protein_ligand"
                })

    return {"nodes": nodes, "edges": edges}


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def process_one_folder(folder):
    pdb_id = folder.name.lower()

    protein_pdb = folder / f"{pdb_id}_protein.pdb"
    pocket_pdb = folder / f"{pdb_id}_pocket.pdb"
    ligand_mol2 = folder / f"{pdb_id}_ligand.mol2"

    protein_json = folder / f"{pdb_id}_protein_graph.json"
    ligand_json = folder / f"{pdb_id}_ligand_graph.json"
    interaction_json = folder / f"{pdb_id}_interaction_graph.json"

    if protein_json.exists() and ligand_json.exists() and interaction_json.exists():
        return "exists"

    # Prefer pocket atoms for compact protein graph if available
    protein_atoms = parse_pdb_atoms(pocket_pdb if pocket_pdb.exists() else protein_pdb, origin="P")
    ligand_atoms, ligand_bonds = parse_mol2_atoms_and_bonds(ligand_mol2)

    if not protein_atoms or not ligand_atoms:
        return "failed"

    protein_graph = make_protein_graph(protein_atoms)
    ligand_graph = make_ligand_graph(ligand_atoms, ligand_bonds)
    interaction_graph = make_interaction_graph(protein_atoms, ligand_atoms)

    save_json(protein_graph, protein_json)
    save_json(ligand_graph, ligand_json)
    save_json(interaction_graph, interaction_json)

    return "created"


def main():
    created = 0
    existing = 0
    failed = 0

    folders = [p for p in DATASET_DIR.iterdir() if p.is_dir()]

    for idx, folder in enumerate(folders, start=1):
        status = process_one_folder(folder)

        if status == "created":
            created += 1
        elif status == "exists":
            existing += 1
        else:
            failed += 1

        if idx % 100 == 0:
            print(f"Processed {idx}/{len(folders)} | Created={created}, Existing={existing}, Failed={failed}")

    print("\nDone.")
    print(f"Created: {created}")
    print(f"Existing: {existing}")
    print(f"Failed: {failed}")


if __name__ == "__main__":
    main()

# ---- notebook cell 2 ----
import os
import pandas as pd
from pathlib import Path

base_path = Path(
    r"C:\Users\sakha\OneDrive\Desktop\Capsule_Network_Review\CapsuleNetwork-main\CapsuleNetwork-main\DataSets\ImmuDeCaps\dataset"
)

holdout_csv = Path(
    r"C:\Users\sakha\OneDrive\Desktop\Capsule_Network_Review\CapsuleNetwork-main\CapsuleNetwork-main\DataSets\ImmuDeCaps\pdb_ids_Affinity\hold_out_set_with_affinity.csv"
)

df = pd.read_csv(holdout_csv).dropna(subset=["Affinity_pK"])

valid = 0
missing = []

for pdb_id in df["PDB_ID"].astype(str).str.lower():
    folder = base_path / pdb_id
    required = [
        folder / f"{pdb_id}_protein_graph.json",
        folder / f"{pdb_id}_ligand_graph.json",
        folder / f"{pdb_id}_interaction_graph.json"
    ]

    if all(p.exists() for p in required):
        valid += 1
    else:
        missing.append(pdb_id)

print("Valid graph folders:", valid)
print("Missing graph folders:", len(missing))
print("Example missing:", missing[:10])

# ---- notebook cell 3 ----

