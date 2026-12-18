import torch
from pamol_baseline.models import (PaperHGNN,PaperMCF,PaperGenerator,PaperMoleculeProjector,
    UnsupervisedDiscriminator,SupervisedDiscriminator,gradient_penalty)


def test_hgnn_keeps_residue_level_embeddings_and_padding_mask():
    model=PaperHGNN(in_dim=34,hidden=16,out_dim=24,dropout=0.0)
    x=torch.randn(2,5,34);g=torch.eye(5).repeat(2,1,1)
    mask=torch.tensor([[1,1,1,1,1],[1,1,1,0,0]],dtype=torch.bool)
    out=model(x,g,mask)
    assert out.shape==(2,5,24)
    assert torch.isfinite(out).all()
    assert torch.allclose(out[1,3:],torch.zeros_like(out[1,3:]))


def test_paper_mcf_consumes_residue_level_cross_features_and_pools_to_pocket():
    model=PaperMCF(dim=16,cond_dim=8,conv_channels=2,residue_chunk_size=2)
    h=torch.randn(2,3,16);s=torch.randn(2,3,16)
    mask=torch.tensor([[1,1,1],[1,1,0]],dtype=torch.bool)
    out=model(h,s,mask)
    assert out.shape==(2,8)
    assert torch.isfinite(out).all()


def test_paper_molecule_projector_maps_morgan_plus_descriptors_to_512():
    model=PaperMoleculeProjector(input_dim=2053)
    x=torch.randn(4,2053)
    assert model(x).shape==(4,512)


def test_b0_generator_and_two_discriminators_are_connected():
    g=PaperGenerator(noise_dim=4,cond_dim=4,out_dim=5)
    d=UnsupervisedDiscriminator(in_dim=5)
    sd=SupervisedDiscriminator(molecule_dim=5,condition_dim=4)
    z=torch.randn(3,4);c=torch.randn(3,4);x=g(z,c)
    assert x.shape==(3,5)
    assert d(x).shape==(3,1) and sd(x,c).shape==(3,1)
    gp=gradient_penalty(d,sd,torch.randn_like(x),x.detach(),c)
    assert gp.ndim==0 and torch.isfinite(gp)
