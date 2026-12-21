# AMM'Q3 Reference Structures and MLP-ShengBTE Workflow

This folder contains the ten reference AMM'Q3 structures used in the paper.

## Required environment

We used the following Python environment for the Nequix calculations reported in the paper.

```text
ase       3.28.0
numpy     2.4.6
PyYAML    6.0.3
phonopy   3.5.1
torch     2.7.0+cu126
jax       0.10.1
lxml      6.1.0
```

The original Nequix environment can be difficult to recreate because package
dependencies have changed. For the example and [regression test](#test),
we recommend **NequIP 0.17.1** with the **NequIP-OAM-L 0.1** model.

### NequIP example environment

We tested the example on Linux with Python 3.11, PyTorch 2.7.0+cu126,
ASE 3.28.0 and Phonopy 3.5.1. You will need an NVIDIA GPU, a compatible
driver, the CUDA toolkit, GCC/G++, `curl` and `tar`. The other package
versions are listed in [requirements-nequip.txt](requirements-nequip.txt).

From the repository root, run the following commands in Bash. Run all
subsequent commands from the `python/` directory.

```bash
cd python
conda create -n lasp-nequip python=3.11 pip -y
conda activate lasp-nequip
export PYTHONNOUSERSITE=1
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-nequip.txt
python -m pip check
```

### Installing thirdorder.py

The workflow uses the `sow` and `reap` commands of `thirdorder_vasp.py`.
In the active environment, run the [installer](install_thirdorder.sh) to
download [thirdorder v1.1.4](https://bitbucket.org/sousaw/thirdorder/src/v1.1.4/)
and build `thirdorder_core` with Cython and spglib 2.7.0.

```bash
bash install_thirdorder.sh
command -v thirdorder_vasp.py
```

The last command should print `$CONDA_PREFIX/bin/thirdorder_vasp.py`.
If you already have a compatible installation, pass its path to
`nnp-kappa.py` with `--thirdorder` and add its directory to `PATH` for the test.

## Optional calculator packages

Install only the packages needed by your chosen ASE calculator. The NequIP
example above can run without Nequix or MACE.

## Input structure

Each structure should contain a `POSCAR` file:

```text
article-10/
├── BaCuScSe3/
│   └── POSCAR
├── BaCuScTe3/
│   └── POSCAR
└── CsZnYS3/
    └── POSCAR
```

## Configuring the neural-network potential

[`nnp-kappa.py`](article-10/nnp-kappa.py) uses the following Nequix settings by default:

```python
CALCULATOR_KIND = "nequix"
NEQUIX_MODEL_NAME = "nequix-oam-1-pft"
NEQUIX_BACKEND = "jax"
NEQUIX_USE_KERNEL = True
```

For the NequIP example, compile the model once on the GPU you will use
for inference. Keep the GPU allocation assigned by your scheduler, or
select a GPU with `CUDA_VISIBLE_DEVICES`.

```bash
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NEQUIP_MODEL="$PWD/NequIP-OAM-L-ASE.nequip.pt2"
nequip-compile nequip.net:mir-group/NequIP-OAM-L:0.1 \
    "$NEQUIP_MODEL" --mode aotinductor --device cuda --target ase
```

The example below passes [nequip_ase.py](nequip_ase.py) to `--calc-factory`.
Its `make_calc()` function loads `NEQUIP_MODEL` and returns an ASE calculator.
To use another potential, supply your own `/path/to/file.py:make_calc`
or edit the built-in `make_calc()` in `nnp-kappa.py`.

## Running the workflow

For a single structure with NequIP:

```bash
python article-10/nnp-kappa.py \
    --poscar article-10/BaCuScSe3/POSCAR \
    --workdir article-10/BaCuScSe3-BTE \
    --calc-factory "$PWD/nequip_ase.py:make_calc" \
    --no-relax \
    --no-relax-cell \
    --no-contcar \
    --fc2-dim 2 2 1 \
    --fc3-dim 2 2 1 \
    --fc3-cutoff -3 \
    --qgrid 12 12 12 \
    --thirdorder "$(command -v thirdorder_vasp.py)"
```

The options `--no-relax` and `--no-relax-cell` disable ionic and cell optimization, respectively. The existing `POSCAR` is used directly.

## Generated results

The output directory will contain:

```text
article-10/
└── BaCuScSe3-BTE/
    ├── CONTROL
    ├── FORCE_CONSTANTS_2ND
    ├── FORCE_CONSTANTS_3RD
    ├── NNP_BTE_REPORT.yaml
    └── NNP_BTE_REPORT.txt
```

The script generates the second- and third-order force constants and a `CONTROL` file for ShengBTE. ShengBTE must be run separately after this workflow.

## Test

Use the NequIP model compiled above and [build LASP-Anon](../README.md#dependencies--compilation)
with Open MPI. The [test script](run_article10.sh) copies all ten `POSCAR`
files from `article-10/` into a new directory, generates the force constants
without relaxing the atoms or the cell, and runs LASP-Anon.

```bash
export BTE_EXE="$(cd .. && pwd)/ShengBTE"
export RUN="$PWD/article-10-test"   # Choose a new directory for each run
bash run_article10.sh "$RUN"
python verify_article10.py "$RUN" --details
```

The solver uses one MPI rank and eight CPU cores per visible GPU. To select
one or two GPUs, set `export CUDA_VISIBLE_DEVICES=0` or
`export CUDA_VISIBLE_DEVICES=0,1` before the test, subject to your allocation.

The [verifier](verify_article10.py) compares the results with the
[NequIP reference values](nequip_article10.csv) at seven temperatures
from 300 to 900 K in 100 K steps. The default tolerances are 1% for each
conductivity and 0.001 THz for each minimum phonon frequency. A successful
run reports `Passed: 10/10 compounds, 70/70 kappa values`.

> **Note:** Deviations of about 1% from the reference lattice thermal
> conductivities are normal in some cases. Changes in the software
> environment, including the PyTorch version, or in the GPU model can
> slightly affect rounding in FP32 force calculations. These differences
> can propagate into the force constants and affect thermal conductivity,
> particularly in compounds with many soft phonon modes. If you encounter 
> any difficulties during testing or wish to report a bug, please feel free to open an issue.
