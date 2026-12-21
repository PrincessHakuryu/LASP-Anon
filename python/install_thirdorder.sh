#!/usr/bin/env bash
# Install the legacy VASP sow/reap interface in the active Linux Conda environment.
set -euo pipefail
: "${CONDA_PREFIX:?Activate the target Conda environment first}"
python -c 'import os, sys; assert os.path.samefile(sys.prefix, os.environ["CONDA_PREFIX"]), "Wrong Python for this Conda environment"'
prefix="$CONDA_PREFIX/opt/thirdorder-1.1.4"
exe="$CONDA_PREFIX/bin/thirdorder_vasp.py"
if [[ -e "$prefix" || -e "$exe" || -L "$exe" ]]; then
    echo "Refusing to overwrite $prefix or $exe. Use a fresh environment." >&2
    exit 1
fi

# thirdorder expects spglib/spglib.h. The pinned spglib wheel ships include/spglib.h.
spg=$(python -c 'from pathlib import Path; import spglib; print(Path(spglib.__file__).resolve().parent)')
lib="$spg/lib64"
[[ -f "$lib/libsymspg.so" ]] || lib="$spg/lib"
if [[ ! -f "$spg/include/spglib.h" || ! -f "$lib/libsymspg.so" ]]; then
    echo "Missing C header or shared library in $spg. Use the Linux spglib 2.7.0 wheel." >&2
    exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
curl -fLsS --retry 3 https://bitbucket.org/sousaw/thirdorder/get/v1.1.4.tar.gz -o "$tmp/src.tar.gz"
tar -xzf "$tmp/src.tar.gz" -C "$tmp"
cd "$tmp/sousaw-thirdorder-7cb4ef0d2e03"
mkdir include
ln -s "$spg/include" include/spglib
CFLAGS="-I$PWD/include ${CFLAGS:-}" LDFLAGS="-L$lib -Wl,-rpath,$lib ${LDFLAGS:-}" \
    python setup.py build_ext --inplace
python -c 'import thirdorder_core, thirdorder_common; print(thirdorder_core.__file__)'
mkdir -p "$CONDA_PREFIX/opt"
mkdir "$prefix"
cp thirdorder_core*.so thirdorder_common.py thirdorder_vasp.py LICENSE "$prefix/"
chmod +x "$prefix/thirdorder_vasp.py"
ln -s "$prefix/thirdorder_vasp.py" "$exe"
echo "Installed $exe"
