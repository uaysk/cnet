#!/bin/sh
set -eu
if [ "$#" -ne 2 ]; then
    printf 'Usage: %s NEW_VENV WHEELHOUSE\n' "$0" >&2
    exit 2
fi
if [ -e "$1" ]; then
    printf 'The environment path must be new.\n' >&2
    exit 2
fi
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
python_exec=${MAMBA3_PYTHON:-python3.15}
"$python_exec" -m venv "$1"
"$1/bin/python" -m pip install --no-index --find-links "$2" --require-hashes -r "$repo/locks/pascal-verified.txt"
"$1/bin/python" -m pip install --no-index --no-deps --no-build-isolation "$repo"
