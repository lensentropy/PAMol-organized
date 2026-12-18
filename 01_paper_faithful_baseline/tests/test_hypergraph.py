import numpy as np
from pamol_baseline.hypergraph import incidence_to_propagation,build_paper_spatial_hypergraph


def test_incidence_to_propagation_is_symmetric_and_finite():
    H=np.array([[1,0,1],[1,1,0],[0,1,1]],dtype=float)
    G=incidence_to_propagation(H)
    assert G.shape==(3,3)
    assert np.allclose(G,G.T,atol=1e-6)
    assert np.isfinite(G).all()
    assert np.all(np.diag(G)>0)


def test_paper_hypergraph_uses_spatial_edges_only_and_excludes_self():
    coords=np.array([[0.,0,0],[4.9,0,0],[5.0,0,0],[10.,0,0]])
    H,G=build_paper_spatial_hypergraph(coords,cutoff=5.0)
    assert H.shape==(4,4)
    assert np.all(np.diag(H)==0)
    assert H[0,1]==1 and H[1,0]==1
    assert H[0,2]==0 and H[2,0]==0  # strict < 5 Å
    assert G.shape==(4,4) and np.isfinite(G).all()


def test_public_code_hyperedge_builder_remains_separate():
    from pamol_baseline.hypergraph import build_pamol_hypergraph
    coords=np.array([[0.,0,0],[1.,0,0],[10.,0,0]])
    features=np.eye(3,34,dtype=float)
    H,G,S=build_pamol_hypergraph(coords,features,cutoff=5.0,sequence_k=2)
    assert H.shape==(3,9)
    assert G.shape==(3,3) and S.shape==(3,6)
