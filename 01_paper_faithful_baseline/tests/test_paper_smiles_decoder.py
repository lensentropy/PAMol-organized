import torch
from rdkit import Chem

from pamol_baseline.molecule_decoding import (
    MorganPhyschemSmilesDecoder, SmilesVocabulary, canonicalize_smiles,
    tokenize_smiles, decode_latent_batch,
)
from pamol_baseline.models import PaperMoleculeProjector


def test_smiles_tokenizer_canonical_roundtrip():
    smiles = canonicalize_smiles("CC(=O)O")
    tokens = tokenize_smiles(smiles)
    assert "(" in tokens and "=" in tokens
    vocab = SmilesVocabulary.build([smiles])
    decoded = vocab.decode(vocab.encode(smiles))
    assert canonicalize_smiles(decoded) == smiles


def test_conditional_decoder_forward_and_generation_shapes():
    smiles = ["CCO", "CC(=O)O"]
    vocab = SmilesVocabulary.build(smiles)
    model = MorganPhyschemSmilesDecoder(len(vocab.token_to_id), embedding_dim=32,
                                        hidden_dim=48, num_layers=2, dropout=0.0)
    z = torch.randn(2, 512)
    encoded = [vocab.encode(s)[:-1] for s in smiles]
    max_len = max(map(len, encoded))
    ids = torch.full((len(encoded), max_len), vocab.pad_id, dtype=torch.long)
    for i, row in enumerate(encoded):
        ids[i, :len(row)] = torch.tensor(row)
    logits = model(z, ids)
    assert logits.shape == (2, ids.shape[1], len(vocab.token_to_id))
    generated = model.generate(z, vocab.bos_id, vocab.eos_id, max_length=12)
    assert generated.shape == (2, 12)


def test_decode_latent_batch_returns_aligned_validity_results():
    smiles = ["CCO", "CCN"]
    vocab = SmilesVocabulary.build(smiles)
    model = MorganPhyschemSmilesDecoder(len(vocab.token_to_id), embedding_dim=16,
                                        hidden_dim=24, num_layers=1, dropout=0.0)
    result = decode_latent_batch(model, torch.randn(3, 512), vocab, max_length=8)
    assert len(result) == 3
    assert all(x is None or Chem.MolFromSmiles(x) is not None for x in result)


def test_projector_feature_normalization_buffers():
    model = PaperMoleculeProjector(input_dim=13, output_dim=512)
    mean = torch.zeros(13); scale = torch.ones(13)
    mean[-5:] = torch.tensor([1., 2., 3., 4., 5.])
    scale[-5:] = torch.tensor([2., 2., 2., 2., 2.])
    model.set_feature_normalization(mean, scale)
    x = torch.zeros(4, 13)
    out = model(x)
    assert out.shape == (4, 512)
    assert torch.equal(model.feature_mean, mean)
    assert torch.equal(model.feature_scale, scale)


def test_decoder_checkpoint_roundtrip(tmp_path):
    from pamol_baseline.models import PaperMoleculeProjector
    from pamol_baseline.molecule_decoding import (
        DECODER_FORMAT, load_paper_decoder_checkpoint, assert_same_projector_state,
    )
    smiles = ["CCO", "CCN"]
    vocab = SmilesVocabulary.build(smiles)
    projector = PaperMoleculeProjector(input_dim=13, output_dim=512)
    decoder = MorganPhyschemSmilesDecoder(len(vocab.token_to_id), embedding_dim=16,
                                          hidden_dim=24, num_layers=1, dropout=0.0)
    config = {"feature_dim": 13, "embedding_dim": 16, "hidden_dim": 24,
              "num_layers": 1, "dropout": 0.0}
    path = tmp_path / "decoder.pt"
    torch.save({"format": DECODER_FORMAT, "projector_state_dict": projector.state_dict(),
                "decoder_state_dict": decoder.state_dict(), "vocabulary": vocab.to_dict(),
                "config": config}, path)
    loaded_projector, loaded_decoder, loaded_vocab, _ = load_paper_decoder_checkpoint(path)
    assert_same_projector_state(projector.state_dict(), loaded_projector.state_dict())
    assert len(loaded_vocab.token_to_id) == len(vocab.token_to_id)
    assert isinstance(loaded_decoder, MorganPhyschemSmilesDecoder)
