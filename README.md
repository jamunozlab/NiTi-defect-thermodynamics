# NiTi Defect Thermodynamics

This repository implements a lightweight, reproducible workflow for generating, running, extracting, and analyzing molecular-dynamics (MD) simulations of B2 NiTi using LAMMPS and a modified embedded-atom method (MEAM) potential. **UTEP (Utilities To Execute Pipelines)** organizes parameter sweeps into simulation directories and experiment manifests.

The same scientific pipeline runs on macOS and the UTEP Jakar HPC cluster. The experiment defines what to calculate, the configuration defines where to calculate it, and the utilities define how to execute it.

## Workflow

1. **Generate:** define parameter sweeps and generate structures and LAMMPS inputs.
2. **Execute:** run locally with MPI on macOS or submit single-node MPI jobs through SLURM on Jakar.
3. **Extract (ETL):** convert thermodynamic output in `log.lammps` to `thermo.npz`.
4. **Fit:** fit a third-order Birch–Murnaghan equation of state (EOS) to energy–volume data using `models/bm_eos.py`.
5. **Build a DataFrame:** summarize experiment-level EOS results using `build_dataframe.py`.

## Requirements

- Python 3, NumPy, pandas, SciPy, Matplotlib
- LAMMPS with MEAM support and an MPI implementation
- Unix-like shell; SLURM on Jakar
- Optional: Jupyter Notebook or JupyterLab

On macOS, activate an existing Conda environment (for example, `moga`) and install dependencies as needed:

```bash
conda activate moga
conda install numpy pandas scipy matplotlib
```

On Jakar, a virtual environment can be maintained outside the repository:

```bash
python3 -m venv /work/$USER/niti_defects/venv
source /work/$USER/niti_defects/venv/bin/activate
python -m pip install numpy pandas scipy matplotlib
```

Only NumPy is needed for the current simulation-generation workflow. The other packages support analysis.

## Repository layout

```text
NiTi-defect-thermodynamics/
├── new_experiment.py                     # Scientific parameter sweeps
├── etl_experiment_lammps.py               # LAMMPS logs to thermo.npz
├── build_dataframe.py                    # Experiment-level EOS summaries
├── UTEP_LAMMPS_experiment_analysis.ipynb
├── models/
│   └── bm_eos.py                         # LammpsExperiment and BM EOS
├── dataframes/
├── utils/
│   ├── config.py                         # Backend, paths, executable
│   ├── default_dictionaries.py           # Simulation defaults
│   ├── new_simulation_from_default.py    # Setup and execution dispatch
│   ├── write_input_from_default.py       # LAMMPS input and B2 structure
│   ├── write_run_sbatch_from_default.py  # Local and SLURM launchers
│   └── lammps_etl_utils.py
├── executables/
│   ├── NiTi.library.meam
│   ├── NiTi.meam
│   └── lmp_mpi                          # macOS executable symlink
├── simulations/
└── experiments/
```

## Configure LAMMPS and UTEP

`utils/config.py` determines repository paths relative to its own location. It selects `mac` on Darwin and `jakar` otherwise. This is a two-platform convention, not general Linux cluster detection. Override it with `NITI_BACKEND=mac` or `NITI_BACKEND=jakar` if appropriate for the machine.

The variable `lammps_executable_path` identifies the executable for the selected backend. The simulation-local executable link retains the name `lmp_mpi` on both platforms. Potential files are linked from `executables/`:

```python
other_files = ["NiTi.library.meam", "NiTi.meam"]
```

Do not add `atoms_positions.data` to `other_files`; it is generated independently for each simulation.

### macOS

The tracked `executables/lmp_mpi` is a symbolic link, not a bundled executable. In the original setup it points to `/opt/homebrew/bin/lmp_mpi`. Install a compatible MPI-enabled LAMMPS with MEAM support. If the local installation differs, configure `lammps_executable_path` in `utils/config.py` or update the local symlink. Avoid committing unintended machine-specific symlink changes.

```bash
./executables/lmp_mpi -h
```

The local launcher generates `runc.sh` and runs each simulation synchronously using `mpirun`.

### Jakar (UTEP HPC)

The validated installation uses LAMMPS `stable_30Sep2026_update1`, GCC 12.2.0, Open MPI 4.1.5, and FFTW 3.3.10. The executable configured in the repository is:

```text
/work/$USER/software/install/lammps-30Sep2026-gnu12-openmpi4/bin/lmp
```

This installation is external to the repository and must already exist (or be installed and the configuration adjusted). The following external environment script is sourced by each generated SLURM job. Create or adapt `/work/$USER/software/lammps_env.sh` to match the installation:

```bash
#!/bin/bash
module purge
module load gnu12/12.2.0
module load openmpi4/4.1.5
module load fftw/3.3.10
export LAMMPS_HOME=/work/$USER/software/install/lammps-30Sep2026-gnu12-openmpi4
export PATH="$LAMMPS_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$LAMMPS_HOME/lib64:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
export OMPI_MCA_pml=ob1
export OMPI_MCA_btl=self,vader,tcp
```

The explicit MPI transport settings resolved hangs observed with the default transport. Single-node MPI has been validated; multi-node execution has not.

The Jakar LAMMPS launcher defaults are:

| Option | Default |
| --- | --- |
| `account` | `jakar_partner_physj` |
| `qos` | `jakar_medium_physj` |
| `partition` | `medium` |
| `nproc` | 4 |
| `mem` | `8G` (per job/node) |
| `time` | `06:00:00` |
| `job_name` | `NiTi` |

These are project-specific defaults, not universal Jakar settings. Override them through `sbatch_options_dict` in `new_experiment.py` as needed. The launcher requests one node, one CPU per MPI rank, and supports 1–40 ranks per simulation. The experiment's explicit `nproc` overrides the launcher default.

For simulation generation on Jakar, a sparse checkout is optional:

```bash
mkdir -p /work/$USER/niti_defects
cd /work/$USER/niti_defects
git clone --depth 1 --filter=blob:none --sparse https://github.com/jamunozlab/NiTi-defect-thermodynamics.git
cd NiTi-defect-thermodynamics
git sparse-checkout set utils executables simulations experiments
```

Use `git sparse-checkout add models dataframes` or disable sparse checkout if additional analysis files are needed. For Git pushes, SSH authentication can be used with an authorized GitHub key:

```bash
ssh -T git@github.com
git remote set-url origin git@github.com:jamunozlab/NiTi-defect-thermodynamics.git
```

### Verify configuration on either platform

```bash
python - <<'PY'
from utils.config import backend, home_path, lammps_executable_path
print('Backend:', backend)
print('Repository:', home_path)
print('Executable:', lammps_executable_path)
print('Executable exists:', lammps_executable_path.is_file())
PY
```

## 1. Generate and run an experiment

Simulation defaults are defined in `utils/default_dictionaries.py`.

| Parameter | Meaning |
| --- | --- |
| `temperature` | Target temperature (K) |
| `timestep` | Integration timestep (ps); current input generator writes 0.005 ps |
| `ntimesteps` | Number of MD steps |
| `logstep` | Thermodynamic output interval |
| `tdamp` | Thermostat damping time (ps) |
| `system_size` | Number of B2 cubic cells per box edge |
| `lattice_parameter` | Cubic B2 lattice parameter (Å) |
| `atom_type_to_reduce` | Species converted to the other species (1 = Ni, 2 = Ti) |
| `reduction_percentage` | Fraction of all sites converted (0–1) |
| `defect_percentage` | Percentage of each current species converted to the other species (0–100) |
| `atom_type_to_remove` | Species selected for vacancies (1 = Ni, 2 = Ti) |
| `vacancy_percentage` | Percentage of the selected species removed (0–100) |
| `random_seed` | Random seed for reproducibility |

B2 has two sites per cubic cell at `(0, 0, 0)` and `(1/2, 1/2, 1/2)`. Structure generation applies composition changes, antisite assignments, and vacancy removal in that order. Integer truncation determines the actual defect counts. Check final atom counts in `atoms_positions.data`; removing atoms changes the atomic fraction relative to the nominal pre-vacancy composition. At off-stoichiometric compositions, complementary antisite generation can also change the composition and undo some constitutional antisites.

Edit the scientific section between `#### SCRIPT SHOULD BE BELOW ####` and `#### SCRIPT SHOULD BE ABOVE ####` in `new_experiment.py`. For example:

```python
experiment_description = (
    "Pristine B2 NiTi lattice-parameter sweep\n"
    "Temperature: 400 K\n"
    "Lattice parameters: 2.81 to 3.20 Angstrom\n"
)

lattice_parameters = [round(2.81 + 0.01 * i, 2) for i in range(40)]

for lattice_parameter in lattice_parameters:
    sim_params_dict = {
        "temperature": 400,
        "lattice_parameter": lattice_parameter,
    }
    sbatch_options_dict = {"nproc": 4}

    simulation_id = new_simulation_from_default(
        default_input_dictionary,
        simulations_path,
        executables_path,
        executable,
        sim_params_dict,
        sbatch_options_dict,
        other_files=other_files,
        submit_job=submit_job,
    )
    simulation_ids.append(simulation_id)

experiment_id = find_next_available_file("experiment", experiments_path)
```

From the repository root, generate directories without execution:

```bash
python new_experiment.py lammps --test
```

To generate **new** directories and execute or submit simulations:

```bash
python new_experiment.py lammps
```

On macOS, simulations execute sequentially with MPI. On Jakar, each simulation is submitted asynchronously with `sbatch`; SLURM controls scheduling and concurrency. Automatic submission through the experiment driver is implemented but has not yet been validated in a production run.

Each simulation directory contains `inputc`, `atoms_positions.data`, `simulation_parameters.json`, executable and potential symlinks, and `runc.sh` (macOS) or `runc.sbatch` (Jakar). The experiment manifest `experiments/experimentXXXXXX` lists its simulation IDs.

To execute an already generated configuration without creating another experiment:

```bash
# macOS (runs in foreground)
bash simulations/simulationXXXXXX/runc.sh

# Jakar
(cd simulations/simulationXXXXXX && sbatch runc.sbatch)
```

Replace `XXXXXX` with the actual ID. These commands launch the full configured simulation, not a short test. Running again in an existing directory can overwrite outputs.

### Monitor calculations

```bash
tail -f simulations/simulationXXXXXX/output.txt
```

On Jakar:

```bash
squeue -u "$USER"
sacct -j JOBID --format=JobID,State,Elapsed,AllocCPUS,TotalCPU,MaxRSS,ExitCode
```

Replace `JOBID` with the submitted job ID. Check `slurm_JOBID.out`, `slurm_JOBID.err`, `output.txt`, and `log.lammps` for diagnostics. Output may be buffered; trajectory files can provide an independent indication of progress. Confirm completion using SLURM state `COMPLETED`, exit code `0:0`, and the LAMMPS `All done` message.

## 2. Extract thermodynamic data (ETL)

After running an experiment:

```bash
python etl_experiment_lammps.py experiment000011
python etl_experiment_lammps.py experiment000011 --verbose
```

The ETL code reads the thermodynamic table associated with the **last LAMMPS `run`**, not the preceding minimization, and writes `simulations/simulationXXXXXX/thermo.npz`.

| Array | Quantity | Units |
| --- | --- | --- |
| `Step` | Timestep index | dimensionless |
| `Temp` | Temperature | K |
| `TotEng` | Total energy of the simulation cell | eV |
| `Press` | Pressure | bar |

Missing or invalid logs are skipped with a warning. Re-running ETL overwrites existing archives for successfully processed simulations. Check that jobs have completed before analysis; a readable log is not proof of completion.

## 3. Fit a Birch–Murnaghan EOS

`models/bm_eos.py` provides `LammpsExperiment`, which loads the thermodynamic archives and fits a third-order Birch–Murnaghan equation to mean total energy per atom versus volume per atom.

```python
from models.bm_eos import LammpsExperiment

experiment = LammpsExperiment("experiment000011", repo_root=".")
fit = experiment.fit_birch_murnaghan(discard_fraction=0.5)
print(fit["a0_A"], fit["B0_GPa"], fit["B0_prime"])
experiment.plot_birch_murnaghan()
```

The default `discard_fraction=0.5` excludes the first half of the thermodynamic samples. The fit returns `E0_eV_per_atom`, `V0_A3_per_atom`, `a0_A`, `B0_eV_per_A3`, `B0_GPa`, `B0_prime`, fit parameters, and covariance.

**Current limitations:** The EOS normalization assumes cubic B2 supercells with exactly `2 * system_size**3` atoms. It must be generalized before analyzing vacancy-containing structures. The fit uses finite-temperature mean internal energy, not Helmholtz free energy; its fitted minimum and curvature are not necessarily the equilibrium volume and isothermal bulk modulus.

## 4. Build and save an experiment-level DataFrame

`build_dataframe.py` accepts one or more experiment manifests and saves one row per experiment. ETL must already have been performed.

```bash
python build_dataframe.py --experiment experiment000011
python build_dataframe.py --experiment experiment000011 experiment000010
python build_dataframe.py \
    --experiment experiment000011 experiment000010 \
    --output_filename bm_selected.pkl \
    --discard_fraction 0.5
```

Default outputs are `dataframes/dataframe000011.pkl` for a single experiment and `dataframes/bm_experiments.pkl` for multiple experiments.

| Column | Description |
| --- | --- |
| `experiment` | Manifest name |
| `n_simulations`, `simulation_ids` | Number and IDs of simulations |
| `temperature_K` | Target temperature, if consistent |
| `x_Ni` | Ni atomic fraction from structure files, if consistent |
| `defect_type` | Currently `unknown` |
| `defect_concentration_percent` | Currently missing (`NaN`) |
| `E0_eV_per_atom`, `V0_A3_per_atom`, `a0_A` | Fitted EOS parameters |
| `B0_eV_per_A3`, `B0_GPa`, `B0_prime` | Fitted modulus and pressure derivative |
| `discard_fraction` | Initial fraction discarded |
| `fit_status`, `fit_error` | Fit status and diagnostic message |

Failed fits are recorded rather than silently dropped. The builder does not rerun LAMMPS or perform ETL. Nominal defect parameters are saved in `simulation_parameters.json`, but the DataFrame builder does not yet incorporate them. Composition alone cannot identify antisite populations.

```python
import pandas as pd

df = pd.read_pickle("dataframes/bm_experiments.pkl")
print(df[["experiment", "temperature_K", "x_Ni", "a0_A", "B0_GPa", "fit_status"]])
```

Only load pickle files from trusted sources.

## 5. Inspect thermodynamic time series

```python
from models.bm_eos import LammpsExperiment

experiment = LammpsExperiment("experiment000011", repo_root=".")
experiment.plot("Temp")
experiment.plot("TotEng")
experiment.plot("Press")
```

`plot()` accepts `simulation_ids` (a string or list) and an existing Matplotlib `ax`. The repository also includes `UTEP_LAMMPS_experiment_analysis.ipynb`.

## Cross-platform validation (December 2026)

The cross-platform utilities were integrated in commit `e3caa4f`. Dry runs generated 13 Ni52Ti48 configurations at 600 K, with lattice parameters 2.94–3.06 Å, on both platforms. Generated launchers were tested on both machines using the 3.00 Å configuration and two MPI ranks. Initial thermodynamic values and step-500 values matched to the reported precision. The Mac run was intentionally stopped after entering MD; the Jakar run (503718) was still progressing at the time of this update. This is not a claim of bitwise reproducibility or full trajectory agreement.

Two earlier Jakar pilot calculations used a separate validation launcher with the same scientific input-generation routines and MEAM environment. Both completed 20,000 MD steps at 300 K (100 ps), with a 20 × 20 × 20 B2 supercell, 160 constitutional Ni antisites, lattice parameter 3.00 Å, and four MPI ranks.

| SLURM job | Ti vacancies | Atoms | Elapsed | CPU time | Exit code |
| --- | ---: | ---: | --- | --- | --- |
| 503708 | 0 | 16000 | 00:46:07 | 03:02:43 | 0:0 |
| 503709 | 1 | 15999 | 00:46:04 | 03:02:31 | 0:0 |

Both reported `All done` and zero dangerous neighbor builds. CPU utilization was approximately 99% of allocated CPU time. These are preliminary performance measurements, not a scaling benchmark. For ensembles of independent simulations, compare CPU cost `nproc × wall time` as well as wall time when selecting MPI rank counts.

## Troubleshooting and generated data

If imports fail, activate the appropriate Conda or virtual environment and install missing dependencies. Check syntax without execution using `python -m py_compile script.py`; use `--help` for supported command-line arguments.

Simulation directories, experiment manifests, and thermodynamic archives are generated data. Git ignores generated simulation and experiment contents while retaining `.gitkeep` placeholders. Check `git status` and `.gitignore` before committing generated DataFrames or changing executable symlinks. MEAM potential files are tracked; LAMMPS itself is not bundled.

Simulation and experiment IDs are local to each checkout. Preserve machine provenance and resolve ID collisions when consolidating datasets. Do not overwrite one machine's results with another's identically named directories.

Monitor storage and file-count quotas on Jakar. The current input writes a separate trajectory snapshot every 500 steps (41 snapshots for a complete 20,000-step run), each approximately 1 MB for the 16,000-atom pilot systems. Large ensembles may require a revised trajectory-retention policy. The scientific MD protocol and dump settings are currently unchanged.
