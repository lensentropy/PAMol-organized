import torch
from generatorlab.models import make_generator
from generatorlab.train_generator import sample_model, zdim


def test_g1_to_g6_forward_and_output_shapes():
    x=torch.randn(2,512);c=torch.randn(2,512)
    for name in ("g1","g2","g3"):
        m=make_generator(name,"concat",512)
        z=torch.randn(2,512)
        assert m(z,c).shape==(2,512)
    g4=make_generator("g4","concat",512)
    recon,mu,logvar=g4(x,c)
    assert recon.shape==x.shape and mu.shape[0]==2 and logvar.shape==mu.shape
    g5=make_generator("g5","concat",512)
    loss=g5(x,c)
    assert loss.ndim==0 and torch.isfinite(loss)
    g6=make_generator("g6","concat",512)
    loss=g6(x,c)
    assert loss.ndim==0 and torch.isfinite(loss)


def test_g4_g5_g6_sampling_shapes():
    c=torch.randn(2,512)
    g4=make_generator("g4","concat",512)
    assert zdim(g4)==64
    assert sample_model(g4,torch.randn(2,zdim(g4)),c).shape==(2,512)
    g5=make_generator("g5","concat",512)
    assert zdim(g5)==512
    assert sample_model(g5,torch.randn(2,zdim(g5)),c,steps=5).shape==(2,512)
    g6=make_generator("g6","concat",512)
    assert zdim(g6)==512
    assert sample_model(g6,torch.randn(2,zdim(g6)),c,steps=5).shape==(2,512)
