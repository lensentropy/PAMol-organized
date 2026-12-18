#!/usr/bin/env bash
set -euo pipefail

p="$HOME/pamol-controlled-repro-v1"
r=/dev/shm/jiangtao_pamol_controlled_v1
py="$HOME/bwm-pamol/env5090/bin/python"
ob=openbabel_wheel-3.1.1.20-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
rd=rdkit-2023.9.5-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
cd "$r/archives"
printf '%s  %s\n' 06090d8280ce3c0edb9fa7e491460785230f9edfc4b2629b3c3d4086a6303247 "$ob" \
  0620912f43019986b859d0c1a63dbf2ff339264ce796483ad7fd01bcb1fa0634 "$rd" | sha256sum -c -

deps="$r/paper_deps"
if [[ ! -s "$deps/environment.json" ]]; then
    mkdir -p "$deps"
    "$py" -m pip --disable-pip-version-check install --no-index --no-deps --target "$deps" "$ob" "$rd"
    PYTHONPATH="$deps" "$py" - <<'PY' > "$deps/environment.json"
import json, sys
from importlib.metadata import version
from openbabel import openbabel
from rdkit import rdBase
assert version("openbabel-wheel") == "3.1.1.20"
assert version("rdkit") == "2023.9.5"
print(json.dumps({"python": sys.version.split()[0], "rdkit": rdBase.rdkitVersion,
                  "openbabel_wheel": version("openbabel-wheel"), "openbabel_c": openbabel.OBReleaseVersion()}, indent=2))
PY
fi
cat "$deps/environment.json"

new="$r/official_panel_pinned"
mkdir -p "$new"
if [[ ! -s "$new/receptor_manifest.json" ]]; then
    cp "$r/official_panel/receptor_manifest.json" "$new"
    cp -a "$r/official_panel/receptors" "$new/"
fi
if [[ ! -s "$new/native_ligands.csv" ]]; then
    PYTHONPATH="$deps" "$py" "$p/source/r2/prepare_native_ligands.py" --panel "$new" \
      --dataset "$HOME/datasets/crossdocked/pocket10/crossdocked_pocket10" \
      --obabel "$HOME/bwm-pamol/env5090/bin/obabel"
fi
cp "$deps/environment.json" "$new"
tar -czf "$r/archives/official_panel_pinned.tgz" -C "$new" \
    receptor_manifest.json receptors native_ligands.csv native_ligands environment.json
sha256sum "$r/archives/official_panel_pinned.tgz"
