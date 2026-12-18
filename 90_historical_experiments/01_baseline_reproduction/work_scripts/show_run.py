import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "train_runs/run_es_01.jsonl"
for line in open(path):
    r = json.loads(line)
    if r.get("stopped"):
        print("STOP:", r)
        continue
    if "quick" not in r:
        print("ep%-4d d %8.3f g %8.3f w %7.3f gn %6.2f  %.2f min" % (
            r["epoch"], r["d_loss"], r["g_loss"], r["wasserstein"], r["grad_norm"], r["minutes"]))
        continue
    q = r["quick"]
    print("ep%-4d d %8.3f g %8.3f w %7.3f | valid %.3f uniq %.2f div %.3f qed %.3f "
          "mmd %.3f cond %+.2f rank %.0f ha %.0f | %s score %.3f | %.1f min (gpu %s%%, %.1fGB)" % (
              r["epoch"], r["d_loss"], r["g_loss"], r["wasserstein"],
              q["validity"], q["uniqueness"], q["diversity"], q["qed"], q["latent_mmd"],
              q["cond_match_corr"], q["latent_eff_rank"], q["ha_median"],
              r.get("state"), r.get("quick_score", 0), r["minutes"],
              r.get("gpu_util"), (r.get("vram_mb") or 0) / 1024.0))
    if "full" in r and r["full"]:
        f = r["full"]["aggregate"]
        print("      full: vina %.3f highaff %.3f dVina %+.3f (%d pockets, %d mols)" % (
            f["vina"], f["high_affinity"], f["delta"], f["pockets"], r["full"]["aggregate"].get("pockets", 0)))
