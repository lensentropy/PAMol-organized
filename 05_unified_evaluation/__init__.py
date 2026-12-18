"""PAMol official-protocol evaluation (IJCAI 2025).

The released `pamol_official/evaluate.py` is the reference for every metric and
for candidate handling.  This package turns it into a runnable CLI without
changing its logic.  The single piece that cannot be copied verbatim is
`utils.crossdock.clean.MolCleaner`, which the public repository never shipped;
see `clean.py` for the drop-in implementation.
"""
