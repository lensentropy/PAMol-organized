import torch, json, sys
from r912.graph_matching import GraphMatchNet
from r912.pairs import PairData
from r912.train_graph_matching import evaluate
ck=torch.load(sys.argv[1],map_location='cpu',weights_only=False)
m=GraphMatchNet(ck['kind'],ck['mode']).cuda(); m.load_state_dict(ck['model']); m.eval()
p=PairData('/home/jiangtao/pamol-modlab/data')
print(json.dumps(evaluate(m,p,'cuda'),indent=1))
