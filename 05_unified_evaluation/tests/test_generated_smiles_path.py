from pathlib import Path
from evaluation.official_evaluate import _generated_smiles_file


def test_resolves_legacy_ddc_latent_name(tmp_path):
    stem = Path("target/pocket")
    p = tmp_path / stem.with_suffix(".latent")
    p.parent.mkdir(parents=True)
    p.write_text("[]")
    assert _generated_smiles_file(tmp_path, stem) == p


def test_resolves_paper_gru_smiles_json_name(tmp_path):
    stem = Path("target/pocket")
    p = tmp_path / Path(str(stem) + ".smiles.json")
    p.parent.mkdir(parents=True)
    p.write_text("[]")
    assert _generated_smiles_file(tmp_path, stem) == p


def test_prefers_legacy_when_both_exist(tmp_path):
    stem = Path("target/pocket")
    legacy = tmp_path / stem.with_suffix(".latent")
    paper = tmp_path / Path(str(stem) + ".smiles.json")
    legacy.parent.mkdir(parents=True)
    legacy.write_text("[]")
    paper.write_text("[]")
    assert _generated_smiles_file(tmp_path, stem) == legacy
