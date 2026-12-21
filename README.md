# LASP-Anon: A GPU-Accelerated Solver for Anharmonic Phonon Boltzmann Transport

**LASP-Anon** is an open-source, GPU-accelerated solver for the linearized Peierls–Boltzmann phonon transport equation (phonon BTE), redesigned upon [ShengBTE v1.5.1](https://bitbucket.org/sousaw/shengbte) as the anharmonic phonon-transport module of the **LASP** (*Large-scale Atomic Simulation with neural network Potential*) platform at Fudan University. It can be used directly on www.laspai.com

By combining directive-based **OpenACC** GPU offloading, **OpenMP** host multithreading, **MPI** multi-GPU parallelism, strictly localized **FP32/FP64 mixed precision**, and **damped Pulay mixing (DIIS)** for self-consistent BTE iterations, LASP-Anon achieves **5–8× overall speedups** over 96-core CPU ShengBTE on a single consumer GPU (e.g., NVIDIA RTX 4090) while maintaining strict drop-in compatibility with all standard ShengBTE input and output files.

---

## Key Features

- **Three-step GPU redesign of `calculate_Vp`**: Decouples candidate screening from third-order IFC tensor contraction via (1) OpenACC GPU screening with 64-bit loop-order keys, (2) host OpenMP 8-bit LSD radix sort restoring deterministic ShengBTE loop order, and (3) uniform flat 1D GPU contraction over all retained three-phonon processes.
- **Zero-rescreening scattering rates (`Ind_driver`)**: Caches and reuses the temperature-independent sorted process list and scattering matrix elements across temperatures without rescreening the Brillouin-zone candidate space, evaluating rates on the GPU with FP32 numerical safeguards and host OpenMP segmented reductions.
- **Damped Pulay mixing (DIIS) iterative BTE solver**: Accelerates and stabilizes self-consistent convergence in strongly normal-scattering or low-symmetry crystals where standard Omini–Sparavigna fixed-point iteration oscillates or diverges (e.g., BAs, graphene, and LiCoO₂).
- **Drop-in ShengBTE compatibility**: Retains 100% compatibility with standard `CONTROL`, `FORCE_CONSTANTS_2ND` / `espresso.ifc2`, `FORCE_CONSTANTS_3RD`, and all `BTE.*` output files.
- **End-to-end MLP + BTE high-throughput workflow (`python/`)**: Coupling with ASE, `phonopy`, `thirdorder.py`, and modern machine-learning interatomic potentials (e.g., Nequix, NequIP, MACE) for rapid force-constant extraction and thermal-conductivity screening.

---

## Repository Structure

```text
LASP-Anon/
├── src/                  # Fortran 90 + OpenACC/OpenMP/MPI solver source code
│   ├── Makefile          # Build rules producing ../ShengBTE executable
│   ├── arch.make         # Compiler, GPU compute capability, MKL/LAPACK, and spglib settings
│   └── *.f90             # Modular solver implementation (see Architecture section below)
├── tests/                # Automated regression test suite (Si, LiCoO2, BAs)
│   ├── run_tests.py      # One-command regression verification script (RTA & Pulay CONV)
│   ├── reference_kappa.json
│   └── Example-*/        # Test input decks
├── example/              # Benchmark systems (Si, BAs, LiCoO2, graphene, Heuslers, etc.)
├── python/               # High-throughput MLP + phonopy + thirdorder.py workflow
│   ├── README.md         # Environment setup and workflow instructions
│   └── article-10/       # nnp-kappa.py driver and reference AMM'Q3 POSCAR structures
└── LICENSE               # GNU General Public License v3.0 (GPLv3)
```

---

## Dependencies & Compilation

### Prerequisites
1. **NVIDIA HPC SDK** (`nvfortran` / `mpif90` with OpenACC and CUDA support; tested with NVHPC 24.5–25.3, CUDA 12.x)
2. **BLAS / LAPACK** (e.g., Intel oneAPI MKL (recommended) or OpenBLAS/Netlib LAPACK providing `dgesv`, `zheev`, etc.)
3. **spglib** (`libsymspg`, C/Fortran crystal-symmetry library, tested with v2.6)

### Portable `src/arch.make` Configuration
Edit `src/arch.make` (or pass environment variables directly to `make`) to match your local `spglib` path and target GPU compute capability (`cc70` = V100, `cc80` = A100, `cc89` = RTX 4090):

```makefile
SPGLIB_LIB ?= /usr/local/lib/libsymspg.so
GPU_ARCH   ?= cc80,cc89

export FFLAGS  = -O2 -Mpreprocess -acc -gpu=$(GPU_ARCH) -Minfo=accel,mp -Minline -traceback -mp
export LDFLAGS = $(SPGLIB_LIB) -Wl,-rpath,$(dir $(SPGLIB_LIB))
export MPIFC   = mpif90
MKL = $(MKLROOT)/lib/intel64/libmkl_lapack95_lp64.a -Wl,--start-group \
      $(MKLROOT)/lib/intel64/libmkl_intel_lp64.a \
      $(MKLROOT)/lib/intel64/libmkl_sequential.a \
      $(MKLROOT)/lib/intel64/libmkl_core.a -Wl,--end-group -lpthread -lm
export LAPACK  = $(MKL)
export LIBS    = $(LAPACK)
```

### Build

```bash
# 1. Load Intel MKL (or set MKLROOT) and NVIDIA HPC SDK environments
#    Verify that `which mpif90` points to the NVIDIA HPC SDK wrapper.
#    An example could be like this to activate the compilation envrionment (intel oneapi is needed).
#    The environment needed by LASP-Anon is the same as OpenACC version of VASP.
install_dir="/path/to/intel/oneapi"
source ${install_dir}/setvars.sh intel64 --force
export NVCOMPILERS=/path/to/your/hpc_sdk/Linux_x86_64
export PATH=$NVCOMPILERS/25.3/compilers/bin:$PATH
export MANPATH=$MANPATH:$NVCOMPILERS/25.3/compilers/man
export PATH=$NVCOMPILERS/25.3/comm_libs/mpi/bin/:$PATH
export LD_LIBRARY_PATH=$NVCOMPILERS/25.3/cuda/12.6/targets/x86_64-linux/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/lib/x86_64-linux-gnu/



# 2. Compile the executable (produces ./ShengBTE in the repository root)
#    You may need to specify the SPGLIB_LIB and GPU_ARCH (cc89 for RTX4090).
cd src
make clean
make -j4 SPGLIB_LIB=/path/to/your/spglib/libsymspg.so GPU_ARCH=cc89
cd ..
```

---

## Usage & `CONTROL` Options

LASP-Anon reads the standard ShengBTE `CONTROL`, `FORCE_CONSTANTS_2ND` (or `espresso.ifc2`), and `FORCE_CONSTANTS_3RD` files in the working directory.

### Additional Optional `CONTROL` Keywords

| Namelist | Keyword | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `&flags` | `itergpu` | `logical` | `.TRUE.` | Offloads the linearized-BTE fixed-point update (`iterationgpu`) to the GPU. On nodes with high CPU core counts and fast memory bandwidth, `.FALSE.` (OpenMP CPU path) can also be selected. |
| `&flags` | `DIIS` | `logical` | `.TRUE.` | Enables damped Pulay mixing (DIIS) to accelerate and stabilize iterative BTE convergence. |
| `&parameters` | `mmax` | `integer` | `6` | Maximum number of trial/residual vector pairs retained in the Pulay mixing history subspace ($m_{\max}$). |
| `&parameters` | `beta_pulay` | `real` | `0.2` | Damping parameter ($\beta_{\text{Pulay}}$) scaling the residual step in Pulay extrapolation. |
| `&parameters` | `alpha` | `real` | `0.5` | Linear-mixing weight ($\alpha_{\text{mix}}$) used during the initial warm-up steps ($m < 3$), automatic ill-conditioned fallback, or plain linear mixing (`DIIS=.FALSE.`). |

### Recommended Hybrid MPI + OpenMP + GPU Execution

Assign **one MPI rank per GPU** and bind OpenMP threads across the host CPU cores associated with that GPU:

```bash
# Single-GPU run with 8 OpenMP host threads
export OMP_NUM_THREADS=8
export OMP_PLACES=cores
export OMP_PROC_BIND=close

mpirun -np 1 /path/to/LASP-Anon/ShengBTE

# Multi-GPU run (e.g., 4 GPUs on one node, 1 MPI rank per GPU, 8 OpenMP threads per rank, intel oneapi)
mpirun -np 4 --map-by numa:PE=8 --bind-to core \
  -x OMP_NUM_THREADS=8 -x OMP_PLACES=cores -x OMP_PROC_BIND=close \
  /path/to/LASP-Anon/ShengBTE
```

*(Note: Ensure `LD_LIBRARY_PATH` includes your `spglib` library directory and NVIDIA HPC SDK runtime libraries.)*

---

## Automated Regression Testing

The `tests/` suite validates both **RTA** (`BTE.KappaTensorVsT_RTA`) and **Pulay-converged** (`BTE.KappaTensorVsT_CONV`) thermal conductivity tensors across three representative crystals:
1. **`Example-Si`**: Diamond-cubic silicon (standard covalent semiconductor with Quantum ESPRESSO `espresso.ifc2`).
2. **`Example-LiCoO2`**: Layered polar oxide (anisotropic tensor with non-analytical Gonze–Lee correction, where unmixed fixed-point iteration fails to converge).
3. **`Example-BAs`**: Zincblende boron arsenide (strong acoustic–optical gap and dominant normal scattering requiring Pulay mixing).

Run the entire verification suite from the repository root with a single command:

```bash
python3 tests/run_tests.py
```

Custom launcher / tolerance options:

```bash
python3 tests/run_tests.py --exe ./ShengBTE --mpi "mpirun -np 1" --omp 8 --rtol 1e-3
```

Each test runs in an isolated temporary directory (`tests/_work/`) and checks that the maximum relative matrix spectral-norm error across all temperatures remains below 0.001.

---

## Software Architecture & Developer Guide

### Source-File Organization (`src/`)

| Source File | Primary Routines | Role & LASP-Anon Modifications |
| :--- | :--- | :--- |
| `ShengBTE.f90` | `program ShengBTE` | Top-level workflow driver, OpenACC device binding (`myid -> GPU`), per-rank prefix-offset construction (`Naccum_*_array`), temperature sweep, and damped Pulay mixing (DIIS) outer loop. |
| `processes.f90` | `NP_driver`, `calculate_Vp`, `sort_pack7_long_int`, `Ind_driver`, `RTA_driver` | **Core GPU three-phonon engine**: OpenACC process counting (`NP_driver`); three-step GPU screening, OpenMP 8-bit LSD radix sort, and flat 1D FP32 contraction (`calculate_Vp`); zero-rescreening GPU rate kernel and OpenMP segmented reduction (`Ind_driver`). |
| `iterations.f90` | `iteration0`, `iteration`, `iterationgpu` | Linearized BTE fixed-point update on CPU (`iteration`) and GPU (`iterationgpu`), with per-temperature host FP32 caching of rate tables, symmetry maps, and isotopic pairs. |
| `dos_routines.f90` | `calc_dos`, `calc_isotopescatt` | Phonon density of states and OpenMP-parallelized Tamura isotopic scattering rates. |
| `phonon_routines.f90` | `eigenDM`, `phonon_phonopy`, `phonon_espresso` | Harmonic dynamical-matrix assembly (including Gonze–Lee non-analytical term), Hermitian diagonalization, and analytical Hellmann–Feynman group velocities. |
| `config.f90` | `read_config`, `symmetry_map` | `CONTROL` namelist parser (extended with `itergpu`, `DIIS`, `mmax`, `beta_pulay`, `alpha`) and full-BZ symmetry equivalence mappings. |
| `conductivity.f90` | `TConduct`, `CumulativeTConduct` | Macroscopic and cumulative lattice thermal conductivity tensor integration over full-BZ modes. |
| `input.f90` | `read2fc`, `read3fc` | Parsers for `FORCE_CONSTANTS_2ND`, `espresso.ifc2`, and sparse `FORCE_CONSTANTS_3RD` triplets (`Ntri`). |
| `symmetry.f90`, `wedgetc.f90` | `wedge`, `spg_*` | Fortran bindings to `spglib` and irreducible Brillouin-zone (IBZ) reduction. |
| `data.f90`, `misc.f90`, `integrals.f90`, `gruneisen.f90`, `scaling.f90` | `twonorm3x3`, `cv`, `kappasg`, `mode_grun` | Physical constants, natural isotope abundances, 3×3 matrix spectral norm (`twonorm3x3`), specific heat, small-grain-limit conductivity, and Grüneisen parameters. |

### Data-Layout Conventions & Extending Physical Models

1. **Strict FP32/FP64 Precision Boundary**:
   All module interfaces, harmonic quantities, stored arrays (`Vp_plus_matrix`, `Gamma_plus`, `rate_scatt`), and Pulay mixing linear algebra (`B`, `F_n`, `R_n_his`) are maintained in **FP64 (`real(dp)`)**. Single-precision (`real(sp)`) shadow arrays (`*_sp`) are strictly local to individual OpenACC kernels inside `processes.f90` and `iterations.f90`.
2. **1D Contiguous Process Cache**:
   Retained absorption and emission processes for each rank's assigned IBZ modes are stored in six 1D integer arrays (`plus_i, plus_kp, plus_ii, plus_j, plus_k, plus_ss`, and `minus_*`) sorted by the 64-bit loop-order key `hcode`. Processes belonging to local IBZ mode `nn` occupy the contiguous slice `Naccum_plus_array(nn) + 1` through `Naccum_plus_array(nn) + N_plus(mm)`.
3. **Adding New Scattering Mechanisms**:
   - **Diagonal relaxation rates (RTA level)**: Evaluate the mode-resolved scattering rate `rate_new(Nbands, Nlist)` in FP64 before or inside the temperature loop in `ShengBTE.f90` and add it to `rate_scatt` alongside `rate_scatt_isotope` prior to computing `tau_zero = 1 / rate_scatt`.
   - **Off-diagonal BTE mode coupling**: Add the corresponding partner-mode coupling sum to `DeltaF` in `iteration` (`iterations.f90`) and `DeltaF_sp` in `iterationgpu` (`iterations.f90`), following the pattern of the `Iso_Ind1 / Iso_Ind2 / Gamma_iso_sp` isotopic kernel. The outer damped Pulay mixing loop in `ShengBTE.f90` requires no modification.

### High-Throughput MLP Workflow (`python/`)
See [`python/README.md`](python/README.md) for configuring ASE + `phonopy` + `thirdorder.py` with machine-learning interatomic potentials (`nnp-kappa.py`) to automate force-constant generation and high-throughput screening.

### Development Roadmap
- Multi-GPU memory chunking / streaming for ultra-dense **q**-point meshes where total retained processes exceed single-GPU VRAM.
- Extension of the three-step GPU screening, sorting, and flat 1D contraction pipeline to four-phonon scattering.
- Improve the treatment of imaginary phonon modes

---

## License

LASP-Anon is distributed under the **GNU General Public License v3.0 (GPLv3)**, inherited from and compliant with ShengBTE. See [`LICENSE`](LICENSE) for full terms.

