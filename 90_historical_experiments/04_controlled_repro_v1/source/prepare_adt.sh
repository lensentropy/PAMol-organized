#!/usr/bin/env bash
set -euo pipefail

r=/dev/shm/jiangtao_pamol_controlled_v1
src="$HOME/pamol-controlled-repro-v1/source/r1"
p="$HOME/bwm-pamol"
tarball="$r/archives/mgltools-1.5.7.tar.gz.part"
sha=73ce4f297fa49c14c8ba4fd3840f358f3e359f2594ddef88b95875ca08d71e22
mkdir -p "$r/adt-src" "$r/adt-home"
printf '%s  %s\n' "$sha" "$tarball" | sha256sum -c -
if [[ ! -x "$r/adt-1.5.7/bin/pythonsh" ]]; then
    tar -xzf "$tarball" -C "$r/adt-src"
    (
        unset LD_LIBRARY_PATH PYTHONHOME PYTHONPATH
        export HOME="$r/adt-home"
        cd "$r/adt-src/mgltools_x86_64Linux2_1.5.7"
        bash ./install.sh -d "$r/adt-1.5.7" </dev/null
    )
fi
"$r/adt-1.5.7/bin/pythonsh" -V
"$p/env5090/bin/python" "$src/prepare_reference_panel.py" \
    --test-csv "$p/data/official/PAMol/data/final_filtered_test.csv" \
    --dataset "$HOME/datasets/crossdocked/pocket10/crossdocked_pocket10" \
    --adt "$r/adt-1.5.7" --out "$r/official_panel"
