from pathlib import Path
import json
import pandas as pd
from rdkit import Chem

from evaluation.metrics import obey_lipinski_official, obey_lipinski_corrected
from evaluation.docking import _cache_key, get_center_from_pdbqt, _parse_score
import evaluation.official_evaluate as oe


def test_lipinski_official_bug_and_corrected_rule_are_both_exposed():
    mol=Chem.MolFromSmiles("C"*23)
    assert mol is not None
    assert obey_lipinski_official(mol) == obey_lipinski_corrected(mol) + 1


def test_docking_cache_key_is_molecule_specific(tmp_path):
    receptor=tmp_path/"pocket.pdbqt"
    receptor.write_text("REMARK CENTER_X 0\n")
    a=_cache_key(receptor,"CCCCCCCCCCCCCCCCCCCCCCC",126,16,"qvina2.1")
    b=_cache_key(receptor,"CC1=CC=CC=C1CCCCCCCCCCCCCCCC",126,16,"qvina2.1")
    assert a!=b
    assert a==_cache_key(receptor,"CCCCCCCCCCCCCCCCCCCCCCC",126,16,"qvina2.1")


def test_center_zero_coordinate_is_not_treated_as_missing(tmp_path):
    p=tmp_path/"r.pdbqt"
    p.write_text("REMARK CENTER_X 0.000\nREMARK CENTER_Y 1.000\nREMARK CENTER_Z 2.000\n")
    assert get_center_from_pdbqt(p)==(0.0,1.0,2.0)


def test_qvina_score_parser():
    text="mode | affinity | dist\n  1       -7.4      0.0\n  2       -6.9      1.0\n"
    assert _parse_score(text)==-7.4


def test_evaluator_uses_each_pockets_own_receptor_and_writes_dev_meta(tmp_path,monkeypatch):
    data_root=tmp_path/"data";test_data=data_root/"crossdock"/"test_data"
    generated=tmp_path/"generated";out=tmp_path/"eval"
    smiles=["C"*23,"CC1=CC=CC=C1CCCCCCCCCCCCCCCC"]
    rows=[]
    for i,pocket in enumerate(("p1","p2")):
        d=test_data/pocket;d.mkdir(parents=True)
        (d/f"{pocket}_pocket10.pdbqt").write_text("dummy receptor")
        pd.DataFrame({"vina":[-7.0 if i==0 else -6.0]}).to_csv(d/f"{pocket}.csv",index=False)
        gd=generated/pocket;gd.mkdir(parents=True)
        (gd/f"{pocket}_pocket10.latent").write_text(json.dumps(smiles))
        rows.append({"pdb_path":f"{pocket}/{pocket}_pocket10.pdb","group":str(i),"key":pocket})
    csv=tmp_path/"dev.csv";pd.DataFrame(rows).to_csv(csv,index=False)
    monkeypatch.setattr(oe,"compute_sa_score",lambda mol,fpscores=None:(5.0,0.55))
    receptors=[]
    def fake_dock(receptor,smile,*args,**kwargs):
        receptors.append(Path(receptor).name)
        return [-7.5 if "p1" in str(receptor) else -6.5]
    monkeypatch.setattr(oe,"calculate_qvina2_score",fake_dock)
    manifest=tmp_path/"sampling_manifest.json"
    manifest.write_text(json.dumps({"mean_seconds_per_target":1.25,"targets":[
        {"pdb_path":"p1/p1_pocket10.pdb","attempts":3,"seconds":1.0},
        {"pdb_path":"p2/p2_pocket10.pdb","attempts":3,"seconds":1.5}]}))
    summary=oe.run_official_evaluation(csv,generated,data_root,out,split="dev",attempts_per_row=None,seed=9,
                                       sampling_manifest=manifest)
    assert summary["n_rows"]==2 and summary["n_generated_attempts"]==6
    assert receptors==["p1_pocket10.pdbqt","p1_pocket10.pdbqt","p2_pocket10.pdbqt","p2_pocket10.pdbqt"]
    meta=json.loads((out/"meta.json").read_text())
    assert meta["split"]=="dev" and meta["attempts_per_row"]==3 and meta["seed"]==9
    per=pd.read_csv(out/"metrics"/"per_pocket.csv")
    assert (per["n_attempts"]==3).all() and (per["validity"]==2/3).all()
    assert summary["Time"]==1.25
