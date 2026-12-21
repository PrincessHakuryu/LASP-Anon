#!/usr/bin/env bash
# One node, one worker per visible GPU for IFCs, then one MPI rank per GPU.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || -z "$1" ]]; then
    echo "Usage: bash run_article10.sh RUN_DIR [all|ifc|bte]" >&2
    exit 2
fi
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
run=$(realpath -m -- "$1")
stage=${2:-all}
case "$stage" in all|ifc|bte) ;; *) echo "Expected all, ifc or bte." >&2; exit 2 ;; esac
: "${CUDA_VISIBLE_DEVICES:?Select a GPU or a comma-separated list of allocated GPUs}"
IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
n=${#gpus[@]}
inputs=("$here"/article-10/*/POSCAR)
[[ ${#inputs[@]} == 10 ]] || { echo "Expected ten article-10 POSCARs." >&2; exit 1; }
cases=()
for poscar in "${inputs[@]}"; do
    name=$(basename "$(dirname "$poscar")")
    cases+=("$name")
done

if [[ $stage != ifc ]]; then
    BTE_EXE=$(realpath -m -- "${BTE_EXE:-$here/../ShengBTE}")
    [[ -f $BTE_EXE && -x $BTE_EXE ]] || { echo "Check BTE_EXE: $BTE_EXE" >&2; exit 1; }
    command -v mpirun >/dev/null
fi
if [[ $stage != bte ]]; then
    : "${NEQUIP_MODEL:?Set NEQUIP_MODEL to your ASE-compiled .nequip.pt2 file}"
    [[ -f $NEQUIP_MODEL ]] || { echo "Model missing: $NEQUIP_MODEL" >&2; exit 1; }
    export NEQUIP_MODEL
    thirdorder=$(command -v thirdorder_vasp.py) || { echo "Install thirdorder v1.1.4 first." >&2; exit 1; }
    command -v phonopy >/dev/null
    # A new directory prevents stale results or accidental changes to the examples.
    mkdir -- "$run"
    for name in "${cases[@]}"; do
        mkdir "$run/$name"
        cp "$here/article-10/$name/POSCAR" "$run/$name/POSCAR"
    done
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python -u "$here/article-10/nnp-kappa.py" --batch-root "$run" \
        --calc-factory "$here/nequip_ase.py:make_calc" --thirdorder "$thirdorder" \
        --no-relax --no-relax-cell --no-contcar \
        --fc2-dim 2 2 1 --fc2-distance 0.01 --fc3-dim 2 2 1 --fc3-cutoff -3 \
        --stability-mesh 12 12 12 --qgrid 12 12 12 \
        --tmin 300 --tmax 900 --tstep 100 --scalebroad 0.1 \
        --parallel-jobs "$n" --gpu-devices "$CUDA_VISIBLE_DEVICES" \
        2>&1 | tee "$run/ifc.log"
fi
[[ $stage != ifc ]] || exit 0

# Solve each material with the full GPU allocation. Protect previous results.
for name in "${cases[@]}"; do
    dir="$run/$name-BTE"
    for file in CONTROL FORCE_CONSTANTS_2ND FORCE_CONSTANTS_3RD NNP_BTE_REPORT.yaml; do
        [[ -s "$dir/$file" ]] || { echo "Missing $dir/$file" >&2; exit 1; }
    done
    if compgen -G "$dir/T[0-9]*K" >/dev/null || [[ -e "$dir/ShengBTE.run.log" || -e "$dir/BTE.KappaTensorVsT_CONV" ]]; then
        echo "Refusing to overwrite solver results in $dir" >&2
        exit 1
    fi
done
export OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=close
for name in "${cases[@]}"; do
    echo "Running $name with $n MPI rank(s)"
    (
        cd "$run/$name-BTE"
        mpirun -np "$n" --map-by numa:PE=8 --bind-to core \
            -x CUDA_VISIBLE_DEVICES -x OMP_NUM_THREADS -x OMP_PLACES -x OMP_PROC_BIND \
            --mca coll_hcoll_enable 0 "$BTE_EXE" </dev/null > ShengBTE.run.log 2>&1 || {
            tail -n 30 ShengBTE.run.log >&2
            exit 1
        }
        grep -a 'normal exit' ShengBTE.run.log || { echo "Check $PWD/ShengBTE.run.log" >&2; exit 1; }
    )
done
