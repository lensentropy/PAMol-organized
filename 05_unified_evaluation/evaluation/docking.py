"""Robust PAMol-compatible QuickVina 2.1 docking.

The physical protocol follows the public release (OpenBabel MMFF94 ligand
preparation, AutoDockTools PDBQT conversion, 126-A box, exhaustiveness=16).
The broken `index=n % 100` cache is replaced by a per-receptor/per-canonical-
SMILES/per-parameter SHA256 cache key. Failed docking is an exception, never a
fake score of 0.
"""
from __future__ import annotations
import hashlib, json, os, re, shutil, subprocess
from pathlib import Path
from rdkit import Chem

_SCORE_RE = re.compile(r"^\s*\d+\s+(-?\d+(?:\.\d+)?)", re.MULTILINE)


def smi_to_pdb(smiles, save_path):
    from openbabel import pybel
    mol = pybel.readstring("smi", smiles)
    if mol is None:
        raise ValueError(f"OpenBabel could not parse SMILES: {smiles}")
    mol.OBMol.StripSalts(10)
    fragments = mol.OBMol.Separate()
    if not fragments:
        raise ValueError(f"No ligand fragment after salt stripping: {smiles}")
    largest = max((pybel.Molecule(f) for f in fragments), key=lambda m: len(m.atoms))
    largest.addh()
    largest.make3D(forcefield="mmff94", steps=100)
    largest.localopt()
    largest.write(format="pdb", filename=str(save_path), overwrite=True)
    if not Path(save_path).is_file() or Path(save_path).stat().st_size == 0:
        raise RuntimeError(f"OpenBabel did not create ligand PDB: {save_path}")
    return Path(save_path)


def pdb_to_pdbqt(ligand_pdb_file, ligand_pdbqt_file, adt_python, prepare_ligand):
    if not adt_python or not prepare_ligand:
        raise ValueError("ADT Python and prepare_ligand4.py paths are required")
    proc = subprocess.run([str(adt_python), str(prepare_ligand), "-l", str(ligand_pdb_file),
                           "-o", str(ligand_pdbqt_file)], capture_output=True, text=True)
    if proc.returncode != 0 or not Path(ligand_pdbqt_file).is_file() or Path(ligand_pdbqt_file).stat().st_size == 0:
        raise RuntimeError(f"PDB->PDBQT failed (rc={proc.returncode}): {proc.stderr[-2000:]}")
    return Path(ligand_pdbqt_file)


def get_center_from_pdbqt(file_path):
    center = {"CENTER_X": None, "CENTER_Y": None, "CENTER_Z": None}
    atom_coords=[]
    with open(file_path,"r",encoding="utf-8",errors="ignore") as f:
        for line in f:
            if line.startswith("REMARK"):
                parts=line.split()
                for key in center:
                    if key in parts:
                        try: center[key]=float(parts[parts.index(key)+1])
                        except (ValueError,IndexError): pass
            elif line.startswith(("ATOM","HETATM")):
                try: atom_coords.append((float(line[30:38]),float(line[38:46]),float(line[46:54])))
                except ValueError: pass
    if all(v is not None for v in center.values()):
        return tuple(center[k] for k in ("CENTER_X","CENTER_Y","CENTER_Z"))
    if atom_coords:
        return tuple(sum(x[i] for x in atom_coords)/len(atom_coords) for i in range(3))
    return None


def _canonical_smiles(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None: raise ValueError(f"Invalid SMILES for docking: {smiles}")
    return Chem.MolToSmiles(mol,isomericSmiles=True)


def _parse_score(text):
    vals=_SCORE_RE.findall(text or "")
    if not vals: return None
    return min(float(x) for x in vals)


def _tool_identity(value):
    if not value:return None
    resolved=shutil.which(str(value)) or str(value)
    path=Path(resolved)
    if not path.is_file():return {"path":str(value),"exists":False}
    st=path.stat();h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return {"path":str(path.resolve()),"size":st.st_size,"mtime_ns":st.st_mtime_ns,"sha256":h.hexdigest()}


def _cache_key(receptor_file, smiles, size, exhaustiveness, qvina_bin, adt_python=None, prepare_ligand=None):
    receptor=Path(receptor_file).resolve();st=receptor.stat()
    payload={"receptor":str(receptor),"receptor_size":st.st_size,"receptor_mtime_ns":st.st_mtime_ns,
             "smiles":_canonical_smiles(smiles),"size":size,"exhaustiveness":exhaustiveness,
             "qvina":_tool_identity(qvina_bin),"adt_python":_tool_identity(adt_python),
             "prepare_ligand":_tool_identity(prepare_ligand)}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def calculate_qvina2_score(receptor_file, sdf_file, out_dir, size=126, exhaustiveness=16,
                           smile_flag=False, return_rdmol=False, index=None,
                           qvina_bin="qvina2.1", adt_python=None, prepare_ligand=None):
    """Return a one-element list containing a real QVina score.

    `index` remains accepted for call compatibility but is intentionally not
    used in the cache key. Two different ligands can never share a cache entry.
    """
    if not smile_flag: raise NotImplementedError("Only the released SMILES docking path is supported")
    receptor=Path(receptor_file)
    if not receptor.is_file(): raise FileNotFoundError(receptor)
    if receptor.suffix.lower()==".pdb": raise ValueError("Provide a prepared receptor .pdbqt")
    smiles=str(sdf_file); canonical=_canonical_smiles(smiles)
    key=_cache_key(receptor,canonical,size,exhaustiveness,qvina_bin,adt_python,prepare_ligand)
    receptor_dir=Path(out_dir)/receptor.stem
    cache_dir=receptor_dir/key
    cache_dir.mkdir(parents=True,exist_ok=True)
    result_json=cache_dir/"result.json"
    if result_json.is_file():
        result=json.loads(result_json.read_text())
        if result.get("cache_key")==key and isinstance(result.get("score"), (float,int)):
            return [float(result["score"])]
    ligand_pdb=cache_dir/"ligand.pdb"
    ligand_pdbqt=cache_dir/"ligand.pdbqt"
    out_pdbqt=cache_dir/"ligand_out.pdbqt"
    log_path=cache_dir/"qvina.log"
    if not ligand_pdb.is_file(): smi_to_pdb(canonical,ligand_pdb)
    if not ligand_pdbqt.is_file(): pdb_to_pdbqt(ligand_pdb,ligand_pdbqt,adt_python,prepare_ligand)
    center=get_center_from_pdbqt(receptor)
    if center is None: raise RuntimeError(f"Could not determine docking box centre from {receptor}")
    cx,cy,cz=center
    cmd=[str(qvina_bin),"--receptor",str(receptor),"--ligand",str(ligand_pdbqt),"--out",str(out_pdbqt),
         "--center_x",f"{cx:.4f}","--center_y",f"{cy:.4f}","--center_z",f"{cz:.4f}",
         "--size_x",str(size),"--size_y",str(size),"--size_z",str(size),
         "--exhaustiveness",str(exhaustiveness)]
    proc=subprocess.run(cmd,capture_output=True,text=True)
    output=(proc.stdout or "")+"\n"+(proc.stderr or "")
    log_path.write_text(output,encoding="utf-8")
    if proc.returncode!=0:
        raise RuntimeError(f"QVina failed (rc={proc.returncode}) for {canonical}: {output[-2000:]}")
    file_text=out_pdbqt.read_text(errors="ignore") if out_pdbqt.is_file() else ""
    score=_parse_score(file_text) if file_text else None
    if score is None: score=_parse_score(output)
    if score is None:
        raise RuntimeError(f"QVina returned no parseable affinity for {canonical}; see {log_path}")
    result_json.write_text(json.dumps({"cache_key":key,"score":score,"smiles":canonical,
                                      "receptor":str(receptor.resolve()),"size":size,
                                      "exhaustiveness":exhaustiveness},indent=2)+"\n")
    if return_rdmol:
        return [score], [None]
    return [score]
