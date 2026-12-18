import json, numpy as np, torch
from pmlab.data import RowData
from pmlab.models import make_generator
from r912.matching_models import MatchingNet
rows=RowData('/home/jiangtao/pamol-modlab/data')
gen=make_generator('g1','mlp').cuda()
ck=torch.load('/home/jiangtao/pamol-modlab/checkpoints/gen_g1_mlp.pt',map_location='cpu',weights_only=False)
gen.load_state_dict(ck.get('ema',ck['model'])); gen.eval()
m=MatchingNet('s1').cuda(); mc=torch.load('/home/jiangtao/pamol-round912/checkpoints/matching_s1_multi.pt',map_location='cpu',weights_only=False)
m.load_state_dict(mc['model']); m.eval()
idx=np.arange(64); z=torch.randn(64,512,device='cuda',generator=torch.Generator(device='cuda').manual_seed(7))
c=torch.from_numpy(rows.cond[idx]).cuda(); cw=torch.roll(c,1,0)
seq=torch.from_numpy(rows.pockets.caches['esm2_640'][0][idx]).cuda()
with torch.no_grad():
 f=gen(z,c); fw=gen(z,cw); cc=gen.cond(c); cwv=gen.cond(cw)
 s=m(seq,f); sw=m(seq[torch.roll(torch.arange(64),1)],f) # wrong pocket
out=dict(
 z_norm=float(z.norm(dim=1).mean()),
 cond_raw_diff=float((c-cw).norm(dim=1).mean()),
 cond_proj_diff=float((cc-cwv).norm(dim=1).mean()),
 cond_proj_norm=float(cc.norm(dim=1).mean()),
 fake_correct_norm=float(f.norm(dim=1).mean()),
 fake_wrong_norm=float(fw.norm(dim=1).mean()),
 fake_diff_norm=float((f-fw).norm(dim=1).mean()),
 fake_diff_cos=float(torch.nn.functional.cosine_similarity(f,fw,dim=1).mean()),
 latent_real_dist=float(((f-torch.from_numpy(rows.x_z[idx]).cuda())**2).sum(1).mean()**0.5),
 score_correct=float(s.mean()), score_wrong_pocket=float(sw.mean()),
 score_correct_vs_wrong_cond=float(s.mean()-m(seq,fw).mean()))
print(json.dumps(out,indent=1)); open('/home/jiangtao/pamol-round912/results/condition_diagnostic.json','w').write(json.dumps(out,indent=1))
