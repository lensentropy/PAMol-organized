from __future__ import annotations
import argparse,csv,json,statistics
from pathlib import Path

METRIC_DIRECTION={"high_affinity_rate":"max","qed_mean":"max","diversity":"max","vina_mean":"min","validity":"max"}


def _norm_pdb_path(value):
    return str(value).replace("\\", "/").strip()


def read_run(path,expected_split,attempts,seed,metric):
    path=Path(path);meta=json.loads((path/"meta.json").read_text())
    if meta.get("split")!=expected_split:raise ValueError(f"{path}: expected split={expected_split}, got {meta.get('split')}")
    if meta.get("cond_mode","correct")!="correct":raise ValueError(f"{path}: selection requires correct-pocket conditions")
    if int(meta.get("attempts_per_row",-1))!=attempts:raise ValueError(f"{path}: attempt budget mismatch")
    if int(meta.get("seed",-1))!=seed:raise ValueError(f"{path}: seed mismatch")
    if meta.get("coordinate_subset") != "coord_ok_true":
        raise ValueError(f"{path}: run must use the shared coord_ok=True comparison subset")
    csv_path=path/"metrics"/"per_pocket.csv"
    if not csv_path.is_file():raise FileNotFoundError(csv_path)
    rows=list(csv.DictReader(csv_path.open(newline="",encoding="utf-8")))
    if not rows:raise ValueError(f"{csv_path}: empty")
    vals=[];finger=[]
    for r in rows:
        if int(r.get("n_attempts",attempts))!=attempts:raise ValueError(f"{path}: per-row attempt mismatch")
        if metric not in r or r[metric] in ("",None):raise ValueError(f"{path}: missing metric {metric}")
        if not r.get("pdb_path") or not r.get("key") or not r.get("group"):
            raise ValueError(f"{path}: per_pocket.csv must include pdb_path, key and group for exact pocket matching")
        vals.append(float(r[metric]))
        finger.append((_norm_pdb_path(r["pdb_path"]),str(r["key"]),str(r["group"])))
    if len(set(finger))!=len(finger):raise ValueError(f"{path}: duplicate pocket identities")
    computed=__import__("hashlib").sha256("\n".join("\t".join(x) for x in sorted(finger)).encode("utf-8")).hexdigest()
    declared=meta.get("pocket_fingerprint")
    if declared and declared!=computed:
        raise ValueError(f"{path}: metadata pocket_fingerprint does not match evaluated per-pocket rows")
    return statistics.mean(vals),sorted(finger),meta


def parse_specs(items,prefix):
    out={}
    for item in items:
        k,sep,v=item.partition("=")
        if not sep or not k.startswith(prefix) or k in out:raise ValueError(f"Bad assignment {item}; expected {prefix}N=DIR")
        out[k]=Path(v)
    if not out:raise ValueError(f"At least one {prefix} run required")
    return out


def main():
    ap=argparse.ArgumentParser(description="Select encoder/generator arms using dev metrics only; never reads test results.")
    ap.add_argument("--baseline",required=True,metavar="E0B0_DEV_RUN")
    ap.add_argument("--encoder",action="append",required=True,metavar="E1=DEV_RUN")
    ap.add_argument("--generator",action="append",required=True,metavar="G1=DEV_RUN")
    ap.add_argument("--attempts",type=int,required=True);ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--metric",choices=list(METRIC_DIRECTION),default="high_affinity_rate")
    ap.add_argument("--top-encoders",type=int,default=2);ap.add_argument("--top-generators",type=int,default=2)
    ap.add_argument("--out",type=Path,required=True);args=ap.parse_args()
    enc=parse_specs(args.encoder,"E");gen=parse_specs(args.generator,"G")
    scores={"baseline":{},"encoders":{},"generators":{}};fingerprint=None;run_meta={}
    base_score,base_fp,base_meta=read_run(args.baseline,"dev",args.attempts,args.seed,args.metric)
    fingerprint=base_fp
    common_train_hash=base_meta.get("train_row_hash")
    if base_meta.get("encoder") not in (None,"E0") or base_meta.get("generator") not in (None,"B0"):
        raise ValueError("--baseline must be an E0/B0 dev run")
    scores["baseline"]={"E0-B0":{"score":base_score,"path":str(Path(args.baseline).resolve())}}
    run_meta["baseline.E0-B0"]=base_meta
    for family,arms in (("encoders",enc),("generators",gen)):
        for arm,path in arms.items():
            score,fp,meta=read_run(path,"dev",args.attempts,args.seed,args.metric)
            if fp!=fingerprint:raise ValueError("All runs must use identical dev pocket paths, keys and groups")
            if meta.get("train_row_hash") != common_train_hash:
                raise ValueError(f"{arm}: train_row_hash differs from the E0/B0 baseline")
            if family=="encoders":
                if meta.get("generator") not in (None,"B0"):
                    raise ValueError(f"{arm} encoder run must use fixed B0 generator")
                if meta.get("encoder") not in (None,arm):
                    raise ValueError(f"{arm} run metadata reports encoder={meta.get('encoder')}")
            if family=="generators":
                if meta.get("encoder") not in (None,"E0"):
                    raise ValueError(f"{arm} generator run must use fixed E0 condition")
                if meta.get("generator") not in (None,arm):
                    raise ValueError(f"{arm} run metadata reports generator={meta.get('generator')}")
            scores[family][arm]={"score":score,"path":str(path.resolve())}
            run_meta[f"{family}.{arm}"]=meta
    reverse=METRIC_DIRECTION[args.metric]=="max"
    sortkey=lambda item:(-item[1]["score"] if reverse else item[1]["score"],item[0])
    top_e=[k for k,v in sorted(scores["encoders"].items(),key=sortkey)[:args.top_encoders]]
    top_g=[k for k,v in sorted(scores["generators"].items(),key=sortkey)[:args.top_generators]]
    encoders=["E0"]+top_e;generators=["B0"]+top_g
    cells=[{"cell":f"{e}-{g}","encoder":e,"generator":g,
            "requires_joint_finetune":not(e=="E0" and g=="B0")} for e in encoders for g in generators]
    report={"selection_split":"dev","metric":args.metric,"direction":METRIC_DIRECTION[args.metric],
            "attempts_per_row":args.attempts,"seed":args.seed,"dev_pockets":len(fingerprint),
            "coordinate_subset":"coord_ok_true","train_row_hash":common_train_hash,
            "dev_pocket_fingerprint":base_meta.get("pocket_fingerprint"),
            "scores":scores,"selected_encoders":encoders,"selected_generators":generators,
            "cross_combinations":cells,"run_meta":run_meta,
            "test_policy":"No test data or test metrics were read by this script."}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as f:json.dump(report,f,indent=2);f.write("\n")
    print(json.dumps({"selected_encoders":encoders,"selected_generators":generators,"cross_combinations":cells},indent=2))

if __name__=="__main__":main()
