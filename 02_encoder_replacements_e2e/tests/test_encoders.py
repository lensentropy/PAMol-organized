import torch
from encoderlab.encoders import GCNEncoder,GATEncoder,SAGEEncoder,EGNNEncoder,BiLSTMEncoder,TransformerSeqEncoder
from encoderlab.joint_models import pad_sequence_ids


def test_graph_encoder_output_dimensions():
    x=torch.randn(2,6,34);g=torch.eye(6).repeat(2,1,1)
    mask=torch.ones(2,6,dtype=torch.bool);coords=torch.randn(2,6,3)
    for model in (GCNEncoder(),GATEncoder(),SAGEEncoder(),EGNNEncoder()):
        out=model(x,g,mask,coords)
        assert out.shape==(2,6,768)
        assert torch.isfinite(out).all()


def test_sequence_encoder_output_dimensions():
    seqs=["ACDEFGHIKLMNPQRSTVWY","MKWVTFISLL"]
    ids,mask=pad_sequence_ids(seqs)
    for model in (BiLSTMEncoder(),TransformerSeqEncoder(d_model=64,layers=1,heads=4,ff=128)):
        out=model(seqs=seqs,ids=ids,mask=mask)
        assert out.shape==(2,20,768)
