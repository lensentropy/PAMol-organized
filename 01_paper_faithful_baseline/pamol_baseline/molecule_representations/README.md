# Molecular representation branches

Two molecule encoders are provided, each with its matching decoder path:

- `paper_morgan_physchem.py`: the paper-described Morgan fingerprint concatenated with LogP, TPSA, MW, HBA, and HBD. The implementation uses radius=2 and 2048 bits, recorded as explicit configuration choices. `PaperMoleculeProjector` maps the raw vector to 512-d `F_m` with a trainable two-layer MLP (input→1024→512, ReLU).
- `ddc_latent.py`: the ChEMBL DDC 512-d latent used by the public GitHub implementation and its DDC decoder.

The public DDC decoder operates on DDC latents. For the paper Morgan+physchem branch, this package provides a matching supplementary decoder under `pamol_baseline/molecule_decoding/` and `train_paper_decoder.py`: a 512-d learned MLP projector followed by a latent-conditioned autoregressive GRU trained with teacher-forced token cross-entropy. Its provenance is the package's engineering completion, documented alongside the original PAMol components.

Train the decoder before Paper B0/E0. The projector is then frozen during adversarial training so the generator and decoder share one stable 512-d feature space. See the parent `README.md` for exact commands, provenance notes, and data split rules.
