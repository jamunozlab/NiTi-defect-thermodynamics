# NiTi Defect Thermodynamics

A lightweight, reproducible workflow for molecular-dynamics simulations of B2 NiTi using LAMMPS and a modified embedded-atom method (MEAM) potential. **UTEP (Utilities To Execute Pipelines)** organizes simulations into experiments; **UTEP-plex** organizes collections of independent experiments. The scientific pipeline is shared between macOS and the UTEP Jakar HPC cluster.

The experiment defines what to calculate, configuration defines where to calculate it, and utilities define how to execute it. Raw simulation output is retained separately from the compact data used for analysis.

## Research datasets

The computational datasets associated with this repository are available through the [Thermodynamics of Point Defects in NiTi](https://zenodo.org/communities/niti-defect-thermodynamics) Zenodo community.

Published datasets (December 8, 2026):

- [1% complementary antisite pairs](https://doi.org/10.5281/zenodo.24976351): 105 experiments, 1,365 simulations.
- [Point-defect formation energies](https://doi.org/10.5281/zenodo.24987805): 45 experiments, 378 simulations.

The constitutional-only and vacancy datasets used in the December 2026 analysis are listed in Section 9. Each dataset is a separate record, not a version of another dataset.

## Workflow

1. Generate atomic configurations, inputs and experiment manifests.
2. Execute locally with MPI or submit jobs to SLURM.
3. Extract thermodynamic data into `thermo.npz`, optionally compressing verified raw output.
4. Fit energy–volume and pressure–volume data to Birch–Murnaghan equations of state (EOS).
5. Build experiment-level pandas DataFrames for scientific analysis.
6. Publish verified datasets on Zenodo.
7. Offload published raw archives to scratch while retaining analysis data in work.

## Requirements and repository layout

Python 3, NumPy, pandas, SciPy, Matplotlib; MPI-enabled LAMMPS with MEAM support; SLURM on Jakar. Jupyter is optional. NumPy alone suffices for generation and ETL.

```text
new_experiment.py                 # Single experiment
new_experiment_plex.py            # Collection of antisite EOS experiments
etl_experiment_lammps.py          # Extraction and optional compression
offload_experiment_raw.py         # Verified raw archive migration
upload_plex_to_zenodo.py          # Dataset packaging and upload
build_dataframe.py                # Experiment-level EOS summaries
UTEP_LAMMPS_experiment_analysis.ipynb
models/bm_eos.py                  # LammpsExperiment and EOS
utils/config.py                   # Backend, paths, executable
utils/default_dictionaries.py
utils/new_simulation_from_default.py
utils/write_input_from_default.py
utils/write_run_sbatch_from_default.py
utils/lammps_etl_utils.py
executables/                      # MEAM files and local executable link
simulations/                      # Generated simulation directories
experiments/                      # Generated experiment manifests
dataframes/                       # Processed experiment summaries
```

On macOS, activate an existing environment (e.g. `conda activate moga`) and install dependencies as needed. On Jakar:

```bash
mkdir -p /work/$USER/niti_defects
python3 -m venv /work/$USER/niti_defects/venv
source /work/$USER/niti_defects/venv/bin/activate
python -m pip install numpy pandas scipy matplotlib
```

## Configuration

`utils/config.py` resolves paths relative to the repository and selects `mac` on Darwin and `jakar` otherwise. Override with `NITI_BACKEND` if necessary. This is a two-platform convention, not generic Linux cluster detection. `lammps_executable_path` identifies the actual executable; simulation-local links retain the name `lmp_mpi`. Potential files `NiTi.library.meam` and `NiTi.meam` are linked from `executables/`. Initial atomic configurations are generated, not linked.

### macOS

The tracked `executables/lmp_mpi` symlink originally points to `/opt/homebrew/bin/lmp_mpi`. Install a compatible LAMMPS or adjust the configuration/local link. Avoid committing unintended machine-specific link changes. Local launchers use `mpirun` synchronously.

### Jakar

The validated installation uses LAMMPS `stable_30Sep2026_update1`, GCC 12.2.0, Open MPI 4.1.5 and FFTW 3.3.10. It is external to the repository. Each generated job sources `/work/$USER/software/lammps_env.sh`:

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

The explicit MPI transport resolved hangs observed with the default transport. Single-node MPI is validated; multi-node execution is not.

| Launcher option | Default |
|---|---|
| account | jakar_partner_physj |
| qos | jakar_medium_physj |
| partition | medium |
| nproc | 4 |
| mem | 8G |
| time | 06:00:00 |
| job_name | NiTi |

These are project-specific settings. Override through `sbatch_options_dict`; the launcher supports 1–40 ranks on one node. SLURM controls concurrency.

Optional sparse checkout:

```bash
cd /work/$USER/niti_defects
git clone --depth 1 --filter=blob:none --sparse https://github.com/jamunozlab/NiTi-defect-thermodynamics.git
cd NiTi-defect-thermodynamics
git sparse-checkout set utils executables simulations experiments
# Include analysis files when needed:
git sparse-checkout add models dataframes
```

For an existing checkout without unpublished local commits, use `git pull --ff-only origin main`. If the working tree is clean but local and remote histories have diverged, fetch and inspect the commits before rebasing:

```bash
git fetch origin
git log --oneline --left-right HEAD...origin/main
git rebase origin/main
git push origin main
```

Resolve any conflicts before pushing; use `git rebase --abort` to return to the pre-rebase state if needed. Avoid force-pushing. The December 2026 Jakar configuration excludes problematic nodes `cnode012` and `cnode039`.

 Authorized SSH users may set the remote to `git@github.com:jamunozlab/NiTi-defect-thermodynamics.git`.

Verify configuration:

```bash
python - <<'PY'
from utils.config import backend, home_path, lammps_executable_path
print(backend, home_path, lammps_executable_path)
print(lammps_executable_path.is_file())
PY
```

## 1. Generate and run an experiment

Edit the scientific section of `new_experiment.py` between the script markers. Each call to `new_simulation_from_default` generates a numbered directory; the experiment manifest lists its simulation IDs.

| Parameter | Meaning |
|---|---|
| temperature | Target temperature (K) |
| timestep | Integration timestep (ps); current input generator writes 0.005 ps |
| ntimesteps | Number of MD steps |
| logstep | Thermodynamic output interval |
| tdamp | Thermostat damping time (ps) |
| system_size | B2 cubic cells per box edge |
| lattice_parameter | Cubic lattice parameter (Å) |
| atom_type_to_reduce | Species converted (1 Ni, 2 Ti) |
| reduction_percentage | Fraction of all sites converted (0–1) |
| defect_percentage | Percentage of each current species converted (0–100) |
| atom_type_to_remove | Species selected for vacancies |
| vacancy_percentage | Percentage of selected species removed (0–100) |
| random_seed | Reproducible random seed |

The B2 basis is `(0,0,0)` and `(1/2,1/2,1/2)`. The legacy generator applies composition changes, antisite assignments and vacancy removal in order. Integer truncation determines actual counts. Legacy `defect_percentage` can change composition and undo constitutional antisites off stoichiometry; use the plex's explicit occupation construction for exact complementary pairs. Vacancies change the atomic fraction relative to the nominal pre-vacancy composition.

```bash
python new_experiment.py lammps --test  # Generate only
python new_experiment.py lammps         # Generate NEW directories and execute/submit
```

For an existing directory, run `bash simulations/simulationXXXXXX/runc.sh` on macOS or `(cd simulations/simulationXXXXXX && sbatch runc.sbatch)` on Jakar. Replace the placeholder with the actual ID. Do not rerun in archived directories without first preserving old output: reruns can overwrite data or conflict with existing archives.

## 2. UTEP-plex: complementary antisites

`new_experiment_plex.py` uses the same simulation utilities and writes a manifest for each independent EOS experiment. Each manifest is created before generation and updated after each simulation is generated, before execution/submission. A partially generated manifest is therefore possible after an interruption.

| Dimension | Production grid |
|---|---|
| Ni atomic percent | 49, 49.5, 50, 50.5, 51, 51.5, 52 |
| Temperature (K) | 200, 300, 400, 500, 600 |
| Seeds | 12345, 12346, 12347 |
| Lattice parameter (Å) | 2.94–3.06, increment 0.01 |
| Supercell | 20 × 20 × 20; 16,000 atoms |
| Complementary antisites | Default: 160 pairs; 320 atoms; configurable |
| Vacancies | None |

The full grid comprises 105 experiments and 1,365 simulations. With N sites and Ni fraction x, let d = round(N(x − 0.5)) and p = round(f N), where f is the complementary pair fraction. The Ni-on-Ti population is max(d,0)+p; the Ti-on-Ni population is max(−d,0)+p. The default complementary pair fraction is 1% of all sites, equivalent to 2% complementary antisite atoms. The `--antisite-pairs` option specifies the pair percentage (not the atom percentage); 2 gives 320 pairs and 640 complementary antisite atoms in a 16,000-site cell. Zero gives constitutional antisites only. Pairs are complementary in species count, not necessarily spatially adjacent. The algorithm selects correctly occupied sites without undoing constitutional defects, asserts the exact populations, and reuses the same occupations across all 13 volumes for a given composition, temperature and seed. The explicit `atom_types` and complementary-defect metadata are saved with simulation parameters. The legacy `defect_percentage` is zero for these explicit configurations; it does not describe their actual antisite population.

```bash
python new_experiment_plex.py lammps --plan
python new_experiment_plex.py lammps -t --compositions 51 --temperatures 400 --seeds 12347
python new_experiment_plex.py lammps --nproc 4
# Separate production campaign, 2% pairs:
python new_experiment_plex.py lammps --antisite-pairs 2 --nproc 4
```

The last command submits the full grid on Jakar; use `--compositions`, `--temperatures`, and `--seeds` to select subsets of the supported grid. Generation-only runs create new IDs; they are not reused by a subsequent production invocation. Check scheduler limits and quotas before submission. The 200 K grid is retained for comparison; B2 stability at low temperature is not assumed.

## 3. Monitor calculations

```bash
squeue -u "$USER" -h -o "%T" | sort | uniq -c
squeue -u "$USER" -t PD -h -o "%r" | sort | uniq -c
sacct -j JOBID --format=JobID,State,Elapsed,AllocCPUS,TotalCPU,MaxRSS,ExitCode
qta_w
du -sh simulations experiments
```

Check `output.txt`, `log.lammps`, and SLURM logs. Confirm completion using scheduler state `COMPLETED`, exit code `0:0`, and LAMMPS completion markers. A pending reason of `QOSGrpCpuLimit` indicates a group CPU limit, not a failed simulation. The current protocol writes 41 trajectory snapshots for a complete 20,000-step run (100 ps), approximately 1 MB each for the pilot systems.

## 4. Extract and optionally compress raw output

```bash
python etl_experiment_lammps.py experiment000011 -v
python etl_experiment_lammps.py experiment000011 --gzip -v
python etl_experiment_lammps.py experiment000011 experiment000012 --gzip
```

The ETL parser reads the last production `run` thermo table, excluding minimization, from `log.lammps` or `log.lammps.gz`. It writes and verifies a temporary compressed NumPy archive before replacing `thermo.npz`.

| Array | Quantity | Units |
|---|---|---|
| Step | Timestep index | dimensionless |
| Temp | Temperature | K |
| E_pair | Pair energy | eV |
| E_mol | Molecular energy | eV |
| TotEng | Total cell energy | eV |
| Press | Pressure | bar |
| PotEng | E_pair + E_mol | eV |
| KinEng | TotEng − PotEng | eV |

The energy decomposition corresponds to the current atomic MEAM protocol; revisit it if additional energy terms are introduced.

With `--gzip`, the utility requires `All done`, a final `Total wall time:` line in `output.txt` (or its gzip equivalent), the expected final timestep from `simulation_parameters.json`, and finite thermo data. Without `--gzip`, ETL can extract partial runs; do not treat such NPZ files as completed data.

After successful ETL, the compression utility compares decompressed contents against originals before removing them. Existing conflicting archives are rejected. Compression level 3 is used. The trajectory archive consolidates existing `dump.NiTi.*` files; it does not independently establish that every expected snapshot exists. SLURM logs are left untouched.

| Raw file | Compressed form |
|---|---|
| dump.NiTi.* | trajectory.tar.gz |
| log.lammps | log.lammps.gz |
| output.txt | output.txt.gz |
| minimized_structure.data | minimized_structure.data.gz |

Keep `thermo.npz`, input, initial structure, parameters, manifests and launchers accessible. Repeated ETL can read compressed logs directly. Repeated `--gzip` passes are supported, but the reported archived count includes already archived simulations successfully processed again. Do not run concurrent ETL or rerun MD in the same simulation directory during archival.

For the December 2026 Jakar production plex specifically (IDs are checkout-local):

```bash
python etl_experiment_lammps.py experiment{000003..000107} --gzip > etl_plex.log 2>&1
```

Incomplete/missing outputs are skipped with warnings; inspect warnings rather than assuming all are expected. Repeat after jobs finish. Use `>>` or a dated log name if previous ETL diagnostics should be preserved. The script does not consult SLURM or guarantee successful scheduler exit status. Reconcile scheduler results, manifests and archive contents before declaring a dataset complete.

```bash
grep -E 'ERROR|Traceback' etl_plex.log
grep 'WARNING:' etl_plex.log | wc -l
find simulations -name 'thermo.npz' | wc -l
find simulations -name 'trajectory.tar.gz' | wc -l
find simulations -type f -name 'dump.NiTi.*' | wc -l
tar -tzf simulations/simulation000000/trajectory.tar.gz
gzip -t simulations/simulation000000/log.lammps.gz
```

Compression is not a backup. Re-extraction requires access to the raw log. Publication and offloading are separate operations described below.

## 5. Fit a Birch–Murnaghan EOS

```python
from models.bm_eos import LammpsExperiment
experiment = LammpsExperiment('experiment000011', repo_root='.')
fit = experiment.fit_birch_murnaghan(discard_fraction=0.5)
print(fit['a0_A'], fit['B0_GPa'], fit['B0_prime'])
experiment.plot_birch_murnaghan()
experiment.plot('Temp')
experiment.plot('TotEng')
experiment.plot('Press')
```

The default discard fraction excludes the first half of the thermo samples. The fit returns equilibrium-fit energy, volume, lattice parameter, modulus, pressure derivative, fit parameters and covariance. The current EOS normalization assumes `2 * system_size**3` atoms and must be generalized for vacancies. The finite-temperature mean internal-energy EOS is not a Helmholtz free-energy EOS; its minimum and curvature need not equal equilibrium volume and isothermal bulk modulus.

## 6. Build experiment-level DataFrames

```bash
python build_dataframe.py --experiment experiment000011
python build_dataframe.py --experiment experiment000011 experiment000010 --output_filename bm_selected.pkl --discard_fraction 0.5
```

ETL must already have been performed. Default outputs are `dataframes/dataframe000011.pkl` for a single experiment and `dataframes/bm_experiments.pkl` for multiple experiments. The builder records experiment and simulation IDs, temperature, Ni fraction, EOS parameters, discard fraction, fit status and fit errors. Failed fits are recorded rather than silently dropped.

```python
import pandas as pd
df = pd.read_pickle('dataframes/bm_experiments.pkl')
print(df[['experiment', 'temperature_K', 'x_Ni', 'a0_A', 'B0_GPa', 'fit_status']])
```

Only load trusted pickle files. The intended architecture separates raw output, per-simulation NPZ data and experiment-level DataFrames. The existing documented analysis interface loads NPZ files through `LammpsExperiment`; the DataFrame builder produces the pickle summaries. Verify the current analysis implementation before moving raw files or assuming that every analysis can run from a pickle alone. Defect type/concentration columns in the existing builder are not yet populated reliably. Extend the builder to preserve seed, constitutional and complementary antisite populations before comparing plex datasets. Composition alone cannot identify antisite populations.

## 7. Publish datasets on Zenodo

Use a separate draft for each scientific dataset. Preserve experiment manifests, simulation parameters, initial structures, inputs, thermodynamic arrays and compressed raw output. Include a README, CITATION.cff and SHA256SUMS.txt. Do not bundle executable or potential symlinks; cite the potential and record its provenance.

The upload utility accepts experiment manifests and a dataset type (`plex` or `formation`). For example, the first Jakar production plex used:

```bash
python upload_plex_to_zenodo.py experiment{000003..000107} --dataset plex --plan
```

For a new draft, substitute its numeric deposit ID below. Supply a Zenodo token with deposit-write permission through the environment, not in source code or Git. In Bash:

```bash
read -r -s -p "Zenodo access token: " ZENODO_TOKEN; echo
export ZENODO_TOKEN
set -o pipefail
python -u upload_plex_to_zenodo.py experiment{000003..000107} \
    --dataset plex \
    --staging-dir /scratch/$USER/zenodo/UTEP-plex-1pct \
    --deposit-id DEPOSIT_ID --upload 2>&1 | tee zenodo_upload.log
```

This is a historical manifest example, not a command to modify the published record. The plex is packaged into seven composition archives, plus a compact thermodynamics archive and checksums. Verify the remote files and metadata before manually publishing. On interruption, rerun with the same draft and staging directory: a verified existing archive was successfully skipped in the December 8 Mac recovery test. An interrupted individual transfer may restart from zero. Use a dated log or `tee -a` to retain diagnostics. On macOS, `caffeinate -i` prevents idle sleep; on Jakar, use a persistent terminal session and follow cluster transfer policies.

## 8. Offload published raw data to scratch

`offload_experiment_raw.py` moves the two largest compressed outputs to a separate filesystem while preserving their original paths through absolute symbolic links. Our policy is to offload only after successful Zenodo publication and verification. The script does not query Zenodo or enforce this policy.

| Retain as regular files in work | Offload to scratch |
|---|---|
| thermo.npz | trajectory.tar.gz |
| simulation_parameters.json | minimized_structure.data.gz |
| inputc, atoms_positions.data | |
| log.lammps.gz, output.txt.gz, SLURM logs | |
| Experiment manifests, analysis code, DataFrames | |

The destination preserves `simulations/simulationXXXXXX/filename`. The utility deduplicates simulation IDs from the supplied manifests, checks for an NPZ, absence of uncompressed snapshots, and completion markers in `output.txt.gz`. It requires both compressed files. It does not validate the NPZ contents, expected snapshot count, scheduler state or publication status.

Default behavior is a dry run; `--plan` makes this explicit. `--execute` copies each file into a temporary destination file, verifies size and SHA-256, synchronizes the file, and installs it without overwriting an existing destination. It verifies the source and destination again before atomically replacing the source with a symbolic link. Existing regular destination files must match; conflicting files or broken/unexpected links cause an error. Already linked files are recognized but not rehashed. Interrupted operations can be rerun with the same destination. This is a per-file operation, not an all-or-nothing transaction. Do not run concurrent offloads, ETL or MD on the same directories.

### Jakar example: first production plex

```bash
python offload_experiment_raw.py experiment{000003..000107} \
    --destination /scratch/$USER/niti_defects/UTEP-plex-1pct --plan
```

Inspect the plan and check destination capacity and applicable quotas. The reported available space is filesystem-wide, not a guarantee of personal allocation. Then:

```bash
OFFLOAD_LOG="offload_plex_1pct_$(date +%Y%m%d_%H%M%S).log"
time python -u offload_experiment_raw.py experiment{000003..000107} \
    --destination /scratch/$USER/niti_defects/UTEP-plex-1pct \
    --execute > "$OFFLOAD_LOG" 2>&1
```

Each newly linked file is logged with its SHA-256 digest. Retain the log. Verify the historical first plex with:

```bash
find simulations/simulation{000035..001399} -type l \
    \( -name 'trajectory.tar.gz' -o -name 'minimized_structure.data.gz' \) | wc -l
find simulations/simulation{000035..001399} -xtype l
find simulations/simulation{000035..001399} -name 'thermo.npz' | wc -l
du -sh /scratch/$USER/niti_defects/UTEP-plex-1pct
qta_w
```

Expected: 2,730 links, no broken links, 1,365 retained NPZ files. For other campaigns use their own manifest IDs and a distinct destination. Scratch is a temporary local cache, not a permanent backup; its retention policy has not been verified. If scratch files are purged, recover them from the published dataset and verify checksums before restoring access. Absolute links are machine-specific; do not assume they will work on another checkout. Packaging utilities that exclude symlinks will omit offloaded archives unless the data are explicitly restored or collected from scratch. Do not republish an offloaded dataset using such a utility without checking archive completeness.

## 9. Vacancy thermodynamics: MJS-E and MJS-P

The December 2026 analysis uses seven independent production datasets with a 2.5 fs integration timestep. Each comprises 105 experiments and 1,365 simulations.

| Dataset | Zenodo record |
|---|---|
| Constitutional antisites only | [25223771](https://zenodo.org/records/25223771) |
| 0.1% Ni vacancies | [25205212](https://zenodo.org/records/25205212) |
| 0.5% Ni vacancies | [25130079](https://zenodo.org/records/25130079) |
| 1% Ni vacancies | [25103465](https://zenodo.org/records/25103465) |
| 0.1% Ti vacancies | [25400841](https://zenodo.org/records/25400841) |
| 0.5% Ti vacancies | [25343156](https://zenodo.org/records/25343156) |
| 1% Ti vacancies | [25296370](https://zenodo.org/records/25296370) |

The grid comprises seven nominal Ni compositions (49–52 at.% in increments of 0.5), five temperatures (200–600 K in increments of 100 K), three random seeds, and 13 lattice parameters (2.94–3.06 Å). The supercell contains 16,000 lattice sites. Vacancy percentages refer to all lattice sites. Composition in the analysis is the actual Ni atomic fraction after vacancy removal. Older 5 fs campaigns are excluded.

### Data organization

Extract the compact thermodynamic archives into separate `zenodo_thermodynamics/record_<ID>/` directories, retaining the original directory structure and metadata. The local data directory is excluded from Git through `.gitignore`. The seven campaigns contain 9,555 thermodynamic NPZ files and 9,555 parameter JSON files, yielding 735 seed-level EOS fits and 245 averaged states.

```bash
find zenodo_thermodynamics -name thermo.npz | wc -l
find zenodo_thermodynamics -name simulation_parameters.json | wc -l
git check-ignore -v zenodo_thermodynamics/
```

### Equations of state and thermodynamic properties

The analysis averages the latter half of each thermodynamic series and independently fits energy–volume and pressure–volume data to Birch–Murnaghan equations of state. Energy and volume are normalized per occupied atom; the conventional cubic lattice parameter is reconstructed using the number of B2 cells.

- **MJS-E:** equilibrium volume is obtained from the minimum of the mean internal energy U(V,T), and the modulus from its curvature. This modulus is not generally the isothermal bulk modulus at finite temperature.
- **MJS-P:** equilibrium volume is obtained from P(V,T)=0, and the isothermal bulk modulus from B_T = -V (dP/dV)_T. Pressure is converted from bar to GPa. This is the preferred method for the manuscript.

The MJS Debye-temperature and vibrational-entropy functions in `models/bm_eos.py` are used to estimate vibrational entropy. The internal energy is evaluated at the selected equilibrium volume. The default free-energy estimate is U - T S_vib; ideal sublattice configurational entropy and the corresponding total estimate are retained separately. This is a model-based estimate, not thermodynamic integration.

### Reproducibility and publication figures

| Tracked path | Contents |
|---|---|
| [analysis_MJS_Zenodo/simulation_means.csv](analysis_MJS_Zenodo/simulation_means.csv) | Extracted simulation averages |
| [analysis_MJS_Zenodo/](analysis_MJS_Zenodo/) | Energy-based seed fits, composition summaries and figures |
| [analysis_MJS_P_Zenodo/](analysis_MJS_P_Zenodo/) | Pressure-based seed fits, composition summaries and figures |
| [analysis_MJS_P_Zenodo/derivatives/](analysis_MJS_P_Zenodo/derivatives/) | Thermal, composition and vacancy derivatives, seed-level results and figures |

The tracked CSV files allow analysis and figure regeneration without downloading Zenodo archives or running LAMMPS. The publication notebooks should also be tracked to make the complete plotting workflow directly executable. At the December 21 checkpoint, the output directories were present on GitHub but the standalone publication notebooks were not present at the repository root.

Figures are generated independently for Ni and Ti vacancies and for each property, allowing assembly in LaTeX. Error bars represent sample standard deviations across three seeds. The 200 K data are retained in the analysis tables but omitted from publication figures because B2 stability is not assumed at this temperature.

### Thermoelastic derivatives

The MJS-P analysis also estimates the linear thermal expansion coefficient, alpha_L = d ln(a)/dT, and the temperature derivative of the isothermal bulk modulus over 300–600 K. For cubic cells, alpha_V = 3 alpha_L. These are effective temperature slopes over the sampled interval, not instantaneous derivatives. Composition and vacancy sensitivities are also retained in the derivative tables. Comparisons at fixed actual composition can involve changes in constitutional antisite populations.

The calculated thermal expansion is positive and the bulk modulus decreases with temperature. Both the thermal expansion coefficient and bulk modulus exhibit maxima near equiatomic composition in the vacancy-free reference. Ti vacancies appear to suppress thermal expansion more strongly than Ni vacancies near equiatomic composition. A possible crossover in the effect of Ti vacancies on thermal softening near 51 at.% Ni warrants further investigation. These trends are simulation results, not experimental validation.

## Validation and performance (December 2026)

Cross-platform integration commit `e3caa4f` was tested with 13 Ni52Ti48 configurations at 600 K on both platforms. Initial and step-500 thermodynamic values agreed to reported precision for the 3.00 Å configuration; this is not full trajectory or bitwise reproducibility validation.

Two Jakar pilot jobs at 300 K, 20³ cells, 160 constitutional Ni antisites, 3.00 Å and four MPI ranks completed 20,000 steps with zero dangerous neighbor builds:

| Job | Ti vacancies | Atoms | Elapsed | Exit code |
|---|---:|---:|---|---|
| 503708 | 0 | 16000 | 00:46:07 | 0:0 |
| 503709 | 1 | 15999 | 00:46:04 | 0:0 |

The pilot ETL produced 41 records and a 3.3 KB NPZ for simulation000000, with a 17 MB trajectory archive and approximately 18 MB total directory size. Repeat ETL from the compressed log succeeded. The seven other pilot configurations were never submitted.

The first production plex completed all 1,365 simulations and the final ETL produced 1,365 NPZ files and trajectory archives, with no remaining uncompressed snapshots or reported warnings. The dataset was published on December 8, 2026 (DOI 10.5281/zenodo.24976351).

The first production offload on December 8 migrated 2,730 files (24,593,805,170 logical bytes; 22.90 GiB) in 12m 21s. Post-operation checks found 2,730 symbolic links, no broken links and 1,365 retained NPZ files. Scratch usage was approximately 23 GiB. Work quota usage fell from 47.35G to 26.34G while the second plex was running. These are net quota measurements, not a controlled storage benchmark. The individual destination checksums have not been independently re-audited after migration.

The second production plex (2% complementary pairs) uses Jakar experiments 000108–000212 and simulations 001400–002764. At the last December 8 checkpoint, 50 jobs were running and 83 pending; final completion and final ETL remain to be verified. The constitutional-only Mac campaign uses experiments 000065–000169; the published reference used in the vacancy analysis is listed in Section 9. IDs are checkout-local.

## Generated data and reproducibility

Simulation and experiment IDs are local to each checkout. Preserve machine provenance and resolve collisions when consolidating results. Git ignores generated simulation and experiment contents while retaining placeholders; inspect `.gitignore` and `git status` before committing generated DataFrames or symlink changes. Potential files are tracked; LAMMPS itself is not bundled. Monitor both byte and file-count quotas. Preserve manifests, parameters, seeds, initial structures, software versions and verified raw archives. The current scientific protocol and snapshot frequency are unchanged by compression.
