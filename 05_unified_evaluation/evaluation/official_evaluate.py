#!/usr/bin/env python3
"""Unified PAMol evaluation with source-compatible metrics and corrected plumbing.

Retained scientific protocol: official MolCleaner substitute, SMILES length
filter, decoder-produced SMILES (DDC or supplementary Paper GRU), SA/QED/LogP/Lipinski, Morgan(2,1024) Diversity,
QVina2.1 size=126/exhaustiveness=16, and HighAffinity = Vina_gen < mean(Vina_ref).

Corrections: receptor path is passed per pocket (no global-variable leakage),
path suffixes use Path.with_suffix, docking cache keys are molecule-unique,
failed docking is excluded rather than scored as 0, and both official-bug-compatible
and corrected Lipinski counts are reported.
"""
from __future__ import annotations
import argparse,json,math,os,time
from dataclasses import dataclass
from pathlib import Path
import numpy as np,pandas as pd
from rdkit import Chem,RDLogger
from .clean import MolCleaner
from .docking import calculate_qvina2_score
from .metrics import (calculate_diversity,compute_sa_score,logp_score,qed_score,
                      obey_lipinski_official,obey_lipinski_corrected)
RDLogger.DisableLog("rdApp.*")

@dataclass
class EvalSettings:
    official_data_root:Path
    qvina_bin:str="qvina2.1"
    adt_python:str|None=None
    prepare_ligand:str|None=None
    pocket_data_dir:Path|None=None


def _test_data_dir(settings):
    if settings.pocket_data_dir is not None:return Path(settings.pocket_data_dir)
    return Path(settings.official_data_root)/"crossdock"/"test_data"

def _normal_pdb_path(pdb_path):
    p=Path(str(pdb_path).replace("\\","/"))
    if p.is_absolute():
        parts=list(p.parts)
        for anchor in ("test_data","train_data","dev_data"):
            if anchor in parts:
                p=Path(*parts[parts.index(anchor)+1:]);break
        else:p=Path(*parts[-2:])
    return str(p)
def _relative_stem(pdb_path):return Path(_normal_pdb_path(pdb_path)).with_suffix("")

def _generated_smiles_file(generated_dir, stem):
    """Resolve per-pocket SMILES produced by either DDC or the Paper GRU decoder."""
    candidates = [Path(generated_dir) / stem.with_suffix(".latent"),
                  Path(generated_dir) / Path(str(stem) + ".smiles.json"),
                  Path(generated_dir) / stem.with_suffix(".smiles")]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]

def _group_value(row,row_index):
    for key in ("group","target_group","group_id"):
        if key in row and pd.notna(row[key]) and str(row[key]).strip():return str(row[key])
    # Match assemble_rows.pocket_key(): first path segment is the default group.
    return _normal_pdb_path(row.get("pdb_path", row_index)).split("/")[0]

def clean_generated_smiles(smiles_all):
    cleaner=MolCleaner();smiles=[];mols=[]
    for raw in smiles_all:
        try:
            cleaned=cleaner.process(raw)
            if cleaned is not None and 20 < len(cleaned) < 120:
                mol=Chem.MolFromSmiles(cleaned)
                if mol is not None:smiles.append(cleaned);mols.append(mol)
        except Exception:continue
    return smiles,mols


def evaluate_molecule(smile,mol,protein_filename,reference_vina,n,settings,out_dir,fpscores=None):
    try:
        _,sa=compute_sa_score(mol,fpscores=fpscores)
        qed=qed_score(mol);logp=logp_score(mol)
        lip_off=obey_lipinski_official(mol);lip_fix=obey_lipinski_corrected(mol)
    except Exception as exc:
        return None,{"stage":"chemistry","error":str(exc)}
    test_dir=_test_data_dir(settings)
    receptor=test_dir/_relative_stem(protein_filename).with_suffix(".pdbqt")
    try:
        score=calculate_qvina2_score(receptor,smile,out_dir,size=126,exhaustiveness=16,
                                     smile_flag=True,return_rdmol=False,index=n,
                                     qvina_bin=settings.qvina_bin,adt_python=settings.adt_python,
                                     prepare_ligand=settings.prepare_ligand)[0]
    except Exception as exc:
        return None,{"stage":"docking","error":str(exc)}
    high=int(float(score)<float(reference_vina))
    return {"smile":smile,"protein_file":protein_filename,
            "metrics":{"SA":float(sa),"QED":float(qed),"logP":float(logp),
                       "Lipinski":float(lip_off),"Lipinski_Official":float(lip_off),
                       "Lipinski_Corrected":float(lip_fix),"vina":float(score),
                       "HighAffinity":high,"rd_vina_score":float(reference_vina)}},None


def _mean(xs):
    vals=[float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return float(np.mean(vals)) if vals else None


def _write_metrics(per_pocket,flat,summary,out_dir):
    out_dir.mkdir(parents=True,exist_ok=True);metrics_dir=out_dir/"metrics";metrics_dir.mkdir(exist_ok=True)
    (out_dir/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n")
    pd.DataFrame(per_pocket).to_csv(out_dir/"per_pocket.csv",index=False)
    pd.DataFrame(per_pocket).to_csv(metrics_dir/"per_pocket.csv",index=False)
    pd.DataFrame(flat).to_csv(out_dir/"molecule_results.csv",index=False)


def run_official_evaluation(test_csv,generated_dir,official_data_root,out_dir,*,fpscores=None,
                            qvina_bin="qvina2.1",adt_python=None,prepare_ligand=None,
                            time_seconds=None,max_rows=None,check_only=False,verbose=True,
                            split="test",attempts_per_row=None,seed=0,cond_mode="correct",
                            checkpoint=None,sampling_manifest=None,pocket_data_dir=None,encoder_name=None,generator_name=None):
    settings=EvalSettings(Path(official_data_root),str(qvina_bin),str(adt_python) if adt_python else None,
                          str(prepare_ligand) if prepare_ligand else None,
                          Path(pocket_data_dir) if pocket_data_dir else None)
    test_csv=Path(test_csv);generated_dir=Path(generated_dir);out_dir=Path(out_dir)
    df=pd.read_csv(test_csv)
    if max_rows is not None:df=df.iloc[:int(max_rows)]
    missing=[];test_dir=_test_data_dir(settings)
    for _,row in df.iterrows():
        pdb=str(row["pdb_path"]);stem=_relative_stem(pdb)
        paths=[_generated_smiles_file(generated_dir,stem),test_dir/stem.with_suffix(".pdbqt"),
               test_dir/stem.parent/(stem.name.replace("_pocket10","")+".csv")]
        missing.extend(str(p) for p in paths if not p.is_file())
    if missing:raise FileNotFoundError(f"Missing {len(missing)} evaluation input(s):\n"+"\n".join(missing[:30]))
    if check_only:return {"inputs_ok":True,"n_rows":len(df)}
    attempts_by_pdb={}
    if sampling_manifest:
        sm=json.loads(Path(sampling_manifest).read_text())
        if time_seconds is None:time_seconds=sm.get("mean_seconds_per_target")
        for target in sm.get("targets",[]):
            if "pdb_path" in target and "attempts" in target:
                attempts_by_pdb[_normal_pdb_path(target["pdb_path"])]=int(target["attempts"])
    results=[];per_pocket=[];diversity=[];failures=[];flat=[];all_generated=[];all_cleaned=[];all_decoded=[]
    t0=time.time()
    for row_index,(_,row) in enumerate(df.iterrows()):
        pdb=str(row["pdb_path"]);stem=_relative_stem(pdb)
        gen_path=_generated_smiles_file(generated_dir,stem)
        ref_path=test_dir/stem.parent/(stem.name.replace("_pocket10","")+".csv")
        ref_df=pd.read_csv(ref_path)
        if "vina" not in ref_df:raise KeyError(f"Reference CSV has no vina column: {ref_path}")
        reference=float(ref_df["vina"].mean())
        smiles_all=json.loads(gen_path.read_text(encoding="utf-8"))
        n_attempts=int(attempts_by_pdb.get(_normal_pdb_path(pdb),attempts_per_row if attempts_per_row is not None else len(smiles_all)))
        if n_attempts < len(smiles_all):
            raise ValueError(f"Decoded valid SMILES ({len(smiles_all)}) exceed recorded generation attempts ({n_attempts}) for {pdb}")
        smiles,mols=clean_generated_smiles(smiles_all)
        pocket_out=test_dir/stem.parent
        row_results=[]
        for n,(smi,mol) in enumerate(zip(smiles,mols)):
            res,fail=evaluate_molecule(smi,mol,pdb,reference,n,settings,pocket_out,fpscores)
            if res is not None:row_results.append(res)
            elif fail is not None:failures.append({"pdb_path":pdb,"smiles":smi,**fail})
        results.extend(row_results)
        div=float(calculate_diversity(mols));diversity.append(div)
        ok=[r["metrics"] for r in row_results]
        vina_neg=[m["vina"] for m in ok if m["vina"]<0]
        canonical=[Chem.MolToSmiles(m,isomericSmiles=True) for m in mols]
        n_unique=len(set(canonical));n_decoded=len(smiles_all);n_valid=len(smiles)
        group=_group_value(row,row_index);key=str(row.get("key",pdb.split("/")[0]))
        rec={"row":row_index,"pdb_path":pdb,"key":key,"group":group,
             "n_attempts":n_attempts,"n_generated":n_attempts,"n_decoded":n_decoded,
             "n_cleaned":n_valid,"n_valid":n_valid,"n_unique":n_unique,
             "validity":n_decoded/max(n_attempts,1),"cleaned_validity":n_valid/max(n_attempts,1),
             "cleaning_rate":n_valid/max(n_decoded,1),"uniqueness":n_unique/max(n_valid,1),
             "n_results":len(ok),"n_vina_negative":len(vina_neg),
             "rd_vina_score":reference,"vina_mean":_mean(vina_neg),"high_affinity_rate":_mean([m["HighAffinity"] for m in ok]),
             "qed_mean":_mean([m["QED"] for m in ok]),"sa_mean":_mean([m["SA"] for m in ok]),
             "logp_mean":_mean([m["logP"] for m in ok]),
             "lipinski_official_mean":_mean([m["Lipinski_Official"] for m in ok]),
             "lipinski_corrected_mean":_mean([m["Lipinski_Corrected"] for m in ok]),
             "diversity":div,
             # Source-compatible capitalized aliases
             "Vina":_mean(vina_neg),"HighAffinity":_mean([m["HighAffinity"] for m in ok]),
             "QED":_mean([m["QED"] for m in ok]),"SA":_mean([m["SA"] for m in ok]),
             "LogP":_mean([m["logP"] for m in ok]),"Lipinski":_mean([m["Lipinski_Official"] for m in ok]),
             "Lipinski_Corrected":_mean([m["Lipinski_Corrected"] for m in ok]),"Diversity":div}
        per_pocket.append(rec);all_generated.append(n_attempts);all_cleaned.append(n_valid);all_decoded.append(n_decoded)
        for r in row_results:
            flat.append({"pdb_path":pdb,"key":key,"group":group,"smile":r["smile"],**r["metrics"]})
        if verbose:print(f"[{row_index+1}/{len(df)}] {pdb}: attempts={n_attempts} cleaned={n_valid} docked={len(ok)} vina<0={len(vina_neg)}",flush=True)
    metric_rows=[r["metrics"] for r in results]
    vina_neg=[m["vina"] for m in metric_rows if m["vina"]<0]
    summary={"protocol":"PAMol public evaluation protocol + cache/failure corrections",
             "split":split,"n_rows":len(df),"n_generated_attempts":int(sum(all_generated)),
             "n_decoded_valid":int(sum(all_decoded)),"n_cleaned":int(sum(all_cleaned)),
             "n_evaluated":len(metric_rows),"n_vina_negative":len(vina_neg),"Vina":_mean(vina_neg),
             "HighAffinity":_mean([m["HighAffinity"] for m in metric_rows]),
             "QED":_mean([m["QED"] for m in metric_rows]),"SA":_mean([m["SA"] for m in metric_rows]),
             "LogP":_mean([m["logP"] for m in metric_rows]),
             "Lipinski":_mean([m["Lipinski_Official"] for m in metric_rows]),
             "Lipinski_Official":_mean([m["Lipinski_Official"] for m in metric_rows]),
             "Lipinski_Corrected":_mean([m["Lipinski_Corrected"] for m in metric_rows]),
             "Diversity":_mean(diversity),"Time":None if time_seconds is None else float(time_seconds),
             "seconds_this_process":time.time()-t0,"docking_failures":len(failures)}
    source_meta_path=generated_dir.parent/"meta.json"
    source_meta=json.loads(source_meta_path.read_text()) if source_meta_path.is_file() else {}
    meta={"split":split,"cond_mode":cond_mode,"attempts_per_row":int(attempts_per_row) if attempts_per_row is not None else (int(np.median(all_generated)) if all_generated else 0),
          "seed":int(seed),"checkpoint":str(checkpoint) if checkpoint else source_meta.get("checkpoint"),
          "encoder":encoder_name or source_meta.get("encoder"),"generator":generator_name or source_meta.get("generator"),
          "n_coord_ok":source_meta.get("n_coord_ok"),"n_coord_fallback":source_meta.get("n_coord_fallback"),
          "coordinate_subset":source_meta.get("coordinate_subset"),
          "pocket_fingerprint":source_meta.get("pocket_fingerprint"),
          "train_row_hash":source_meta.get("train_row_hash"),
          "n_rows":len(df),"n_pockets":len(per_pocket),"time_seconds_per_target":summary["Time"],
          "evaluation_protocol":summary["protocol"]}
    _write_metrics(per_pocket,flat,summary,out_dir)
    (out_dir/"meta.json").write_text(json.dumps(meta,indent=2)+"\n")
    (out_dir/"docking_failures.json").write_text(json.dumps(failures,indent=2)+"\n")
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-csv",required=True);ap.add_argument("--generated-dir",required=True)
    ap.add_argument("--official-data-root",required=True);ap.add_argument("--pocket-data-dir",default=None,
                    help="Optional split-specific directory containing receptor PDBQT and reference pocket CSV files.")
    ap.add_argument("--out",required=True)
    ap.add_argument("--fpscores",default=None);ap.add_argument("--qvina-bin",default=os.environ.get("PAMOL_QVINA_BIN","qvina2.1"))
    ap.add_argument("--adt-python",default=os.environ.get("PAMOL_ADT_PYTHON"));ap.add_argument("--prepare-ligand",default=os.environ.get("PAMOL_PREPARE_LIGAND"))
    ap.add_argument("--time-seconds",type=float,default=None);ap.add_argument("--sampling-manifest",default=None)
    ap.add_argument("--max-rows",type=int,default=None);ap.add_argument("--check-inputs-only",action="store_true")
    ap.add_argument("--split",choices=["dev","test"],default="test");ap.add_argument("--attempts-per-row",type=int,default=None)
    ap.add_argument("--seed",type=int,default=0);ap.add_argument("--cond-mode",choices=["correct","wrong","none"],default="correct")
    ap.add_argument("--checkpoint",default=None);ap.add_argument("--encoder",default=None);ap.add_argument("--generator",default=None)
    args=ap.parse_args()
    summary=run_official_evaluation(args.test_csv,args.generated_dir,args.official_data_root,args.out,
        fpscores=args.fpscores,qvina_bin=args.qvina_bin,adt_python=args.adt_python,
        prepare_ligand=args.prepare_ligand,time_seconds=args.time_seconds,max_rows=args.max_rows,
        check_only=args.check_inputs_only,split=args.split,attempts_per_row=args.attempts_per_row,
        seed=args.seed,cond_mode=args.cond_mode,checkpoint=args.checkpoint,sampling_manifest=args.sampling_manifest,
        pocket_data_dir=args.pocket_data_dir,encoder_name=args.encoder,generator_name=args.generator)
    print(json.dumps(summary,indent=2,ensure_ascii=False))

if __name__=="__main__":main()
