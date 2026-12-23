# NiTi Defect Thermodynamics

A lightweight, reproducible workflow for molecular-dynamics simulations of B2 NiTi using LAMMPS and a modified embedded-atom method (MEAM) potential. **UTEP (Utilities To Execute Pipelines)** organizes simulations into experiments; **UTEP-plex** organizes collections of independent experiments. The scientific pipeline is shared between macOS and the UTEP Jakar HPC cluster.

The experiment defines what to calculate, configuration defines where to calculate it, and utilities define how to execute it. Raw simulation output is retained separately from the compact data used for analysis.

## Research datasets

Published datasets are available through the [Thermodynamics of Point Defects in NiTi](https://zenodo.org/communities/niti-defect-thermodynamics) Zenodo community.

### Revised production campaign (2.5 fs timestep)

Completed and published on December 23, 2026. Each plex contains 105 experiments and 1,365 simulations.

| Dataset | Zenodo DOI | Jakar experiment IDs | Jakar simulation IDs |
|---|---|---|---|
| Constitutional antisites only | [10.5281/zenodo.25223771](https://doi.org/10.5281/zenodo.25223771) | 000739–000843 | 009591–010955 |
| 0.1% Ni vacancies | [10.5281/zenodo.25205212](https://doi.org/10.5281/zenodo.25205212) | 000634–000738 | 008226–009590 |
| 0.5% Ni vacancies | [10.5281/zenodo.25130079](https://doi.org/10.5281/zenodo.25130079) | 000529–000633 | 006861–008225 |
| 1% Ni vacancies | [10.5281/zenodo.25103465](https://doi.org/10.5281/zenodo.25103465) | 000424–000528 | 005496–006860 |
| 0.1% Ti vacancies | [10.5281/zenodo.25400841](https://doi.org/10.5281/zenodo.25400841) | 001054–001158 | 013686–015050 |
| 0.5% Ti vacancies | [10.5281/zenodo.25343156](https://doi.org/10.5281/zenodo.25343156) | 000949–001053 | 012321–013685 |
| 1% Ti vacancies | [10.5281/zenodo.25296370](https://doi.org/10.5281/zenodo.25296370) | 000844–000948 | 010956–012320 |
| 1% complementary antisite pairs | [10.5281/zenodo.25437066](https://doi.org/10.5281/zenodo.25437066) | 001159–001263 | 015051–016415 |
| 2% complementary antisite pairs | [10.5281/zenodo.25497890](https://doi.org/10.5281/zenodo.25497890) | 001264–001368 | 016416–017780 |
| 3% complementary antisite pairs | [10.5281/zenodo.25548096](https://doi.org/10.5281/zenodo.25548096) | 001369–001473 | 017781–019145 |

The 1% Ni vacancy link refers to the updated record used in the MJS-P analysis (the earlier record is [25096389](https://zenodo.org/records/25096389)). The ten plexes represent distinct scientific datasets, not successive versions of one dataset.

| Campaign statistic | Total |
|---|---:|
| Published production plexes | 10 |
| Independent EOS experiments | 1,050 |
| Production simulations | 13,650 |
| MD integration steps | 409,500,000 |
| Aggregate MD duration | 1.023750 µs |
| Thermodynamic records | 423,150 |
| Scheduled trajectory configurations | 423,150 |
| Published data volume | Approximately 200 GB |

The aggregate duration is the sum over independent simulations, not a single continuous trajectory. All ten plexes completed ETL and publication. The scheduled trajectory count is based on the output interval; it is not an independent audit of every archive member.

### Earlier datasets

| Dataset | Zenodo DOI |
|---|---|
| Constitutional antisites only (5 fs) | [10.5281/zenodo.24989004](https://doi.org/10.5281/zenodo.24989004) |
| 1% complementary antisite pairs (5 fs) | [10.5281/zenodo.24976351](https://doi.org/10.5281/zenodo.24976351) |
| 2% complementary antisite pairs (5 fs) | [10.5281/zenodo.24991783](https://doi.org/10.5281/zenodo.24991783) |
| 3% complementary antisite pairs (5 fs) | [10.5281/zenodo.25031332](https://doi.org/10.5281/zenodo.25031332) |
| Point-defect formation energies | [10.5281/zenodo.24987805](https://doi.org/10.5281/zenodo.24987805) |

The earlier 5 fs EOS campaigns are retained for provenance but excluded from the revised production analysis because numerical integration instabilities were observed in defective configurations. The separate formation-energy dataset contains 45 experiments and 378 simulations and is not included in the revised campaign totals.

## Workflow

1. Generate atomic configurations, inputs and experiment manifests.
2. Execute locally with MPI or submit jobs to SLURM.
3. Extract thermodynamic data into `thermo.npz`, optionally compressing verified raw output.
4. Fit energy–volume and pressure–volume data to Birch–Murnaghan equations of state (EOS).
5. Build experiment-level summaries and calculate thermodynamic properties.
6. Publish verified datasets on Zenodo.
7. Archive published simulations to scratch, retaining experiment manifests in work.

## Requirements and repository layout

Python 3, NumPy, pandas, SciPy, Matplotlib; MPI-enabled LAMMPS with MEAM support; SLURM on Jakar. Jupyter is optional. NumPy suffices for generation and basic ETL. HELD/BvK phonon analysis additionally uses Phonopy.

```text
new_experiment.py                  # Single experiment
new_experiment_plex.py             # Antisite EOS plex
new_experiment_vacancy_plex.py     # Vacancy EOS plex
etl_experiment_lammps.py           # Extraction and optional compression
etl_experiment_held.py             # Instantaneous force-constant fitting
etl_experiment_bvk.py              # Effective phonon and entropy calculations
offload_experiment_raw.py          # Verified per-file migration
archive_experiment_plex.py         # Complete plex archival
upload_plex_to_zenodo.py           # Dataset packaging and upload
build_dataframe.py                 # Experiment-level EOS summaries
UTEP_LAMMPS_experiment_analysis.ipynb
models/bm_eos.py                   # EOS and MJS models
models/HELD.py                     # HELD force-constant representation
models/BvK.py                      # BvK and BvK+ lattice dynamics
utils/config.py                    # Backend, paths, executable
utils/default_dictionaries.py
utils/new_simulation_from_default.py
utils/write_input_from_default.py
utils/write_run_sbatch_from_default.py
utils/lammps_etl_utils.py
executables/                       # MEAM files and local executable link
simulations/                       # Generated simulation directories
experiments/                       # Generated experiment manifests
dataframes/                        # Processed experiment summaries
analysis_MJS_Zenodo/               # Energy-based analysis
analysis_MJS_P_Zenodo/             # Pressure-based analysis
analysis_HELD/                     # Lattice-dynamics analysis outputs
```

On macOS, activate an existing environment (e.g. `conda activate moga`). On Jakar:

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
| exclude | cnode012,cnode039 |

These are project-specific settings. Override through `sbatch_options_dict`; the launcher supports 1–40 ranks on one node. SLURM controls concurrency.

Optional sparse checkout:

```bash
cd /work/$USER/niti_defects
git clone --depth 1 --filter=blob:none --sparse https://github.com/jamunozlab/NiTi-defect-thermodynamics.git
cd NiTi-defect-thermodynamics
git sparse-checkout set utils executables simulations experiments
git sparse-checkout add models dataframes  # when needed
```

For an existing checkout without unpublished local commits, use `git pull --ff-only origin main`. If histories diverge, fetch and inspect `git log --oneline --left-right HEAD...origin/main` before deciding whether to rebase. Avoid force-pushing. Authorized SSH users may set the remote to `git@github.com:jamunozlab/NiTi-defect-thermodynamics.git`.

## 1. Generate and run an experiment

**Important post-campaign limitation:** simulation IDs are currently allocated using existing directory names. Archival removes those directories. Do not generate new simulations in the Jakar production checkout until persistent ID allocation is implemented or the numbering is otherwise safely advanced. The next unused IDs after the December 23 campaign are `simulation019146` and `experiment001474`. Retain manifests to preserve the historical mapping. IDs are checkout-local.

Edit the scientific section of `new_experiment.py`. Each call to `new_simulation_from_default` generates a numbered directory; the experiment manifest lists its simulation IDs.

| Parameter | Meaning |
|---|---|
| temperature | Target temperature (K) |
| timestep | Integration timestep (ps) |
| ntimesteps | Number of MD steps |
| logstep | Thermodynamic output interval (steps) |
| dumpstep | Trajectory output interval (steps) |
| tdamp | Thermostat damping time (ps) |
| system_size | B2 cubic cells per box edge |
| lattice_parameter | Cubic lattice parameter (Å) |
| atom_type_to_reduce | Species converted (1 Ni, 2 Ti) |
| reduction_percentage | Fraction of all sites converted (0–1) |
| defect_percentage | Percentage of each current species converted (0–100) |
| atom_type_to_remove | Species selected for vacancies |
| vacancy_percentage | Legacy percentage of selected species removed (0–100) |
| random_seed | Reproducible random seed |

The B2 basis is `(0,0,0)` and `(1/2,1/2,1/2)`. The legacy generator applies composition changes, antisite assignments and vacancy removal in order. Integer truncation determines actual counts. Legacy `defect_percentage` can change composition and undo constitutional antisites off stoichiometry; use the plex's explicit occupation construction for exact complementary pairs.

```bash
python new_experiment.py lammps --test  # Generate only
python new_experiment.py lammps         # Generate NEW directories and execute/submit
```

These and subsequent generation examples assume safe ID allocation. For an existing directory, run `bash simulations/simulationXXXXXX/runc.sh` on macOS or `(cd simulations/simulationXXXXXX && sbatch runc.sbatch)` on Jakar. Preserve previous output before rerunning.

## 2. UTEP-plex: production protocol

| Dimension | Revised production grid |
|---|---|
| Nominal Ni atomic percent | 49, 49.5, 50, 50.5, 51, 51.5, 52 |
| Temperature (K) | 200, 300, 400, 500, 600 |
| Seeds | 12345, 12346, 12347 |
| Lattice parameter (Å) | 2.94–3.06, increment 0.01 |
| Supercell | 20 × 20 × 20 B2 cells; 16,000 sites |
| Ensemble | NVT, after energy minimization |
| Timestep | 0.0025 ps (2.5 fs) |
| MD steps | 30,000 |
| Duration | 75 ps |
| Thermostat damping | 0.5 ps |
| Thermo and trajectory intervals | 1,000 steps (2.5 ps) |
| Expected records per run | 31, including step zero |
| MPI ranks | 4 on Jakar |

Each manifest is created before generation and updated after each simulation is generated, before execution/submission. A partially generated manifest is therefore possible after an interruption. The 200 K grid is retained for comparison; B2 stability at low temperature is not assumed.

### Complementary antisites

With N sites and nominal Ni fraction x, let d = round(N(x − 0.5)) and p = round(f N), where f is the complementary pair fraction. The Ni-on-Ti population is max(d,0)+p; the Ti-on-Ni population is max(−d,0)+p. The `--antisite-pairs` option specifies the pair percentage relative to all sites, not the fraction of atoms occupying antisites. Pairs are complementary in species count, not necessarily spatially adjacent.

| Pair percentage | Pairs | Complementary antisite atoms |
|---|---:|---:|
| 0 | 0 | 0 |
| 1 | 160 | 320 |
| 2 | 320 | 640 |
| 3 | 480 | 960 |

The algorithm selects correctly occupied sites without undoing constitutional defects, asserts exact populations and reuses the same occupations across all 13 volumes for a given composition, temperature and seed. Explicit `atom_types` and complementary-defect metadata are saved with simulation parameters. The legacy `defect_percentage` is zero for these explicit configurations.

```bash
python new_experiment_plex.py lammps --plan
python new_experiment_plex.py lammps -t --compositions 51 --temperatures 400 --seeds 12347
python new_experiment_plex.py lammps --antisite-pairs 0 --nproc 4
python new_experiment_plex.py lammps --antisite-pairs 3 --nproc 4
```

### Vacancies

`new_experiment_vacancy_plex.py` constructs constitutional antisites first and removes correctly occupied sites of the selected species. Vacancy percentages refer to all 16,000 sites, unlike the legacy species-relative `vacancy_percentage`. No complementary antisite pairs are added. Actual Ni atomic fraction changes after vacancy removal and must be used in composition-dependent analysis.

| Vacancy percentage | Vacancies | Occupied atoms |
|---|---:|---:|
| 0.1 | 16 | 15,984 |
| 0.5 | 80 | 15,920 |
| 1 | 160 | 15,840 |

```bash
python new_experiment_vacancy_plex.py lammps --vacancy-species Ni --vacancy-percent 0.1 --plan
python new_experiment_vacancy_plex.py lammps --vacancy-species Ti --vacancy-percent 1 --nproc 4
```

Production commands submit the full grid on Jakar. Select subsets with `--compositions`, `--temperatures` and `--seeds`. Generation-only runs create new IDs. Check scheduler limits and both storage and file-count quotas before submission.

## 3. Monitor calculations

```bash
squeue -u "$USER" -h -o "%T" | sort | uniq -c
squeue -u "$USER" -t PD -h -o "%r" | sort | uniq -c
sacct -j JOBID --format=JobID,State,Elapsed,AllocCPUS,TotalCPU,MaxRSS,ExitCode
qta_w
du -sh simulations experiments
find /work/$USER | wc -l
```

Confirm scheduler state `COMPLETED`, exit code `0:0`, and LAMMPS completion markers. `QOSGrpCpuLimit` is a group CPU limit, not a failed simulation. Retain job-to-simulation mappings and failed-attempt logs; reconcile the latest successful attempt per simulation rather than requiring every historical job to have succeeded. Preserve partial outputs before resubmission.

During the revised campaign, at most two full plexes were kept in flight, with incremental ETL and publication/archival before further submissions. This policy reduced pressure on the work filesystem's file-count quota.

## 4. Extract and optionally compress raw output

```bash
python etl_experiment_lammps.py experiment000011 -v
python etl_experiment_lammps.py experiment000011 --gzip -v
python etl_experiment_lammps.py experiment000011 experiment000012 --gzip
```

The ETL parser reads the last production `run` thermo table, excluding minimization, from `log.lammps` or `log.lammps.gz`. It writes and verifies a temporary compressed NumPy archive before replacing `thermo.npz`. The December 2026 ETL extension supports default and custom thermo output; the following arrays describe the revised production datasets.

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

The energy decomposition corresponds to the atomic MEAM protocol; revisit it if additional energy terms are introduced.

With `--gzip`, the utility checks completion markers (`All done` and final `Total wall time:`) in the native LAMMPS log, the expected final timestep and finite thermo data. Commit [`47c7d64`](https://github.com/jamunozlab/NiTi-defect-thermodynamics/commit/47c7d64eb5682d1dc47ede9eece0c25490554969) corrected the completion check to use `log.lammps` (or its compressed equivalent) rather than MPI standard output. In the macOS HELD campaign, 47 runs had MPI termination warnings despite complete native logs and all 501 expected snapshots. All 47 subsequently passed ETL and archival without repeating MD. MPI diagnostics are retained in `output.txt.gz`; runtime warnings are not by themselves evidence of scientific completion or failure. Without `--gzip`, ETL can extract partial runs; do not treat such NPZ files as completed data. Compression compares decompressed contents against originals before removal; existing conflicting archives are rejected.

| Raw file | Compressed form |
|---|---|
| dump.NiTi.* | trajectory.tar.gz |
| log.lammps | log.lammps.gz |
| output.txt | output.txt.gz |
| minimized_structure.data | minimized_structure.data.gz |

Trajectory dumps contain `id type x y z fx fy fz` in LAMMPS metal units, with Ni type 1 and Ti type 2. The archive consolidates existing snapshots but does not independently establish that every expected snapshot exists. SLURM logs remain untouched. Repeated ETL can read compressed logs; repeated `--gzip` counts may include already archived simulations. Do not run concurrent ETL or rerun MD in the same directory during archival.

For a production plex, use its manifest range (historical example):

```bash
python etl_experiment_lammps.py experiment{001369..001473} --gzip > etl_plex.log 2>&1
```

Incomplete/missing outputs are skipped with warnings; inspect warnings and repeat after jobs finish. Reconcile scheduler results, manifests and archive contents before declaring completion. Production QC checks required files, finite thermo arrays and the expected 31 steps from 0 to 30000. Temperature means, fluctuations and deviations are scientific diagnostics, not automatic rejection criteria for unattended publication. Compression is not a backup.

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

The default discard fraction excludes the first half of the thermo samples. The fit returns equilibrium-fit energy, volume, lattice parameter, modulus, pressure derivative, fit parameters and covariance. The legacy EOS interface assumes `2 * system_size**3` atoms; use vacancy-aware normalization for defective systems. The finite-temperature mean internal-energy EOS is not a Helmholtz free-energy EOS; its minimum and curvature need not equal equilibrium volume and isothermal bulk modulus.

## 6. Build experiment-level DataFrames

```bash
python build_dataframe.py --experiment experiment000011
python build_dataframe.py --experiment experiment000011 experiment000010 --output_filename bm_selected.pkl --discard_fraction 0.5
```

ETL must already have been performed. Default outputs are `dataframes/dataframe000011.pkl` for a single experiment and `dataframes/bm_experiments.pkl` for multiple experiments. Failed fits are recorded rather than silently dropped.

```python
import pandas as pd
df = pd.read_pickle('dataframes/bm_experiments.pkl')
print(df[['experiment', 'temperature_K', 'x_Ni', 'a0_A', 'B0_GPa', 'fit_status']])
```

Only load trusted pickle files. Preserve seed, actual composition, occupied-atom count and constitutional/complementary defect populations in comparative analysis. Composition alone cannot identify antisite populations. The legacy builder's defect metadata and vacancy normalization require review before use with the full revised campaign.

## 7. Publish datasets on Zenodo

Use a separate draft for each scientific dataset. Preserve experiment manifests, simulation parameters, initial structures, inputs, thermodynamic arrays and compressed raw output. Cite the potential and record its provenance; do not bundle executable or potential symlinks.

The upload utility accepts experiment manifests and dataset type (`plex` or `formation`). For a new draft, substitute the actual manifest range and numeric deposit ID. Supply a deposit-write token through the environment, never in source code or Git.

```bash
python upload_plex_to_zenodo.py experiment{001369..001473} --dataset plex --plan
read -r -s -p "Zenodo access token: " ZENODO_TOKEN; echo
export ZENODO_TOKEN
set -o pipefail
python -u upload_plex_to_zenodo.py experiment{001369..001473} \
    --dataset plex --staging-dir /scratch/$USER/zenodo/plex \
    --deposit-id DEPOSIT_ID --upload 2>&1 | tee zenodo_upload.log
```

The range is a historical example, not an instruction to modify a published record. Restore archived simulation directories before packaging them again. Each revised plex contains seven composition tar archives, `thermodynamics.tar.gz`, and `SHA256SUMS.txt`. The compact archive contains manifests, NPZ arrays, parameter JSON and inputs; initial structures and trajectories are in the full composition archives. The uploader verifies remote size and MD5 and records SHA-256 checksums. Verify remote files and metadata before manually publishing. On interruption, rerun with the same draft and staging directory; verified existing archives are skipped, but an interrupted individual transfer may restart from zero. Use dated logs or `tee -a`. On macOS, `caffeinate -i` prevents idle sleep; on Jakar, use a persistent terminal session and follow cluster transfer policies.

## 8. Offload and archive published data

### Per-file offloading (earlier workflow)

`offload_experiment_raw.py` moves `trajectory.tar.gz` and `minimized_structure.data.gz` to scratch, preserving original paths through absolute symbolic links. It retains NPZ, inputs, initial structures, parameters, logs and manifests in work. Default behavior is a dry run; `--execute` verifies size and SHA-256 before replacing source files with links. Conflicting destinations are rejected. Already linked files are recognized but not rehashed. This is a per-file operation, not an all-or-nothing transaction.

```bash
python offload_experiment_raw.py experiment{000003..000107} \
    --destination /scratch/$USER/niti_defects/UTEP-plex-1pct --plan
```

Absolute links are machine-specific. Packaging tools that exclude symlinks require the raw files to be restored or explicitly collected. The utility does not validate publication, scheduler state, NPZ contents or expected snapshot count.

### Complete plex archival (revised workflow)

To reduce both storage and file-count usage, `archive_experiment_plex.py` consolidates complete simulation directories and manifests into a single tar archive. The script compares the archive with the originals, verifies the inventory and SHA-256 checksum, and optionally removes simulation directories while retaining the experiment manifests.

Historical final-plex example (run only when the source directories exist):

```bash
python archive_experiment_plex.py experiment{001369..001473} \
    --destination /scratch/$USER/niti_defects/UTEP-plex-antisite-3pct-2p5fs --plan

# After verified publication and review of the plan:
python -u archive_experiment_plex.py experiment{001369..001473} \
    --destination /scratch/$USER/niti_defects/UTEP-plex-antisite-3pct-2p5fs \
    --execute --remove-originals --confirm-published
```

The confirmation flag is an operator assertion; the utility does not query Zenodo. It does not perform ETL or check scheduler state. Do not archive active simulations. The archive directory contains `complete_plex.tar`, `contents.txt` and `SHA256SUMS.txt`.

```bash
cd /scratch/$USER/niti_defects/UTEP-plex-antisite-3pct-2p5fs
sha256sum -c SHA256SUMS.txt
```

Scratch is a temporary local cache, not a permanent backup. Recover data from Zenodo if scratch files are purged. Check destination capacity and applicable quotas; filesystem-wide available space is not a guarantee of personal allocation. Preserve manifests and prevent reuse of archived IDs.

## 9. Vacancy thermodynamics: MJS-E and MJS-P

The December 2026 vacancy analysis uses seven of the ten revised production datasets: the constitutional-only reference and the six species-specific vacancy plexes listed above. These contain 9,555 thermodynamic NPZ files and 9,555 parameter JSON files, yielding 735 seed-level EOS fits and 245 averaged states. The three complementary-antisite plexes are additional published datasets; the vacancy-analysis counts do not include them.

### Data organization

Extract compact thermodynamic archives into separate `zenodo_thermodynamics/record_<ID>/` directories, retaining original structure and metadata. The local data directory is excluded from Git through `.gitignore`.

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

The tracked CSV files allow analysis and figure regeneration without downloading Zenodo archives or running LAMMPS. At the December 21 checkpoint, the standalone publication notebooks were not present at the repository root; tracking them would make the complete plotting workflow directly executable.

Figures are generated independently for Ni and Ti vacancies and for each property, allowing assembly in LaTeX. Error bars represent sample standard deviations across three seeds. The 200 K data are retained in the analysis tables but omitted from publication figures because B2 stability is not assumed at this temperature.

### Thermoelastic derivatives

The MJS-P analysis also estimates the linear thermal expansion coefficient, alpha_L = d ln(a)/dT, and the temperature derivative of the isothermal bulk modulus over 300–600 K. For cubic cells, alpha_V = 3 alpha_L. These are effective temperature slopes over the sampled interval, not instantaneous derivatives. Composition and vacancy sensitivities are retained in the derivative tables. Comparisons at fixed actual composition can involve changes in constitutional antisite populations.

The calculated thermal expansion is positive and the bulk modulus decreases with temperature. Both the thermal expansion coefficient and bulk modulus exhibit maxima near equiatomic composition in the vacancy-free reference. Ti vacancies appear to suppress thermal expansion more strongly than Ni vacancies near equiatomic composition. A possible crossover in the effect of Ti vacancies on thermal softening near 51 at.% Ni warrants further investigation. These trends are simulation results, not experimental validation.

## 10. Lattice dynamics: HELD and BvK thermodynamics

HELD (Harmonic Ensemble of Lattice Dynamics) fits instantaneous effective Born–von Kármán (BvK) force constants to atomic displacements and forces sampled from MD. HELD 2.0 extends the representation to antisites and vacancies in B2 NiTi. These calculations are distinct from the published Jakar MJS production datasets.

### Long-duration macOS campaign

Completed and inventoried on December 23, 2026. Each plex contains four experiments (one per temperature), each with 13 lattice parameters. IDs below are local to the macOS checkout and must not be confused with Jakar IDs.

| Plex | Experiment IDs | Simulation IDs | Defects per 2,000 sites |
|---|---|---|---|
| Pristine | 000179–000182 | 002036–002087 | 0 |
| Ni antisites | 000183–000186 | 002088–002139 | 20 |
| Ni vacancies 1% | 000187–000190 | 002140–002191 | 20 |
| Ti vacancies 1% | 000191–000194 | 002192–002243 | 20 |
| Complementary antisite pairs 1% | 000195–000198 | 002244–002295 | 20 pairs |
| Ti antisites | 000199–000202 | 002296–002347 | 20 |
| Ti vacancies 0.5% | 000203–000206 | 002348–002399 | 10 |
| Ti vacancies 0.1% | 000207–000210 | 002400–002451 | 2 |
| Complementary antisite pairs 2% | 000211–000214 | 002452–002503 | 40 pairs |
| Complementary antisite pairs 3% | 000215–000218 | 002504–002555 | 60 pairs |

The pristine experiments were generated in temperature order 400, 300, 500, 600 K; the remaining plexes use 300, 400, 500, 600 K. Concentrations are relative to all lattice sites. Complementary pairs contain one Ni-on-Ti and one Ti-on-Ni antisite per pair, without requiring spatial adjacency. Vacancy concentrations are defined relative to sites, not occupied atoms. The legacy vacancy generator takes percentages relative to the selected species; for an initially equiatomic configuration, these are twice the site-relative percentages.

| Parameter | Long-duration HELD protocol |
|---|---|
| Temperature | 300, 400, 500, 600 K |
| Lattice parameter | 2.94–3.06 Å, increment 0.01 Å |
| Supercell | 10 × 10 × 10 B2 cells; 2,000 sites |
| Ensemble | NVT following minimization |
| Timestep | 0.005 ps (5 fs) |
| Integration steps | 1,000,000 |
| Duration | 5 ns |
| Thermostat damping | 0.5 ps |
| Thermodynamic output interval | 1,000 steps (5 ps) |
| Trajectory output interval | 2,000 steps (10 ps) |
| Random seed | 12345 |
| HELD production interval | 100–5,000 ps, inclusive |
| Expected snapshots | 501 total; 491 used for HELD |

This is a separate 5 fs campaign, not a reinstatement of the earlier excluded 5 fs Jakar EOS datasets. Completion checks do not establish timestep convergence. Concentration comparisons use a single seed per state; configurational variability across independent realizations is not quantified by the temporal ensemble.

### Final inventory

| Check | Passed |
|---|---:|
| Completed MD | 520/520 |
| Available trajectories | 520/520 |
| Compressed trajectory archives | 520/520 |
| LAMMPS thermodynamic ETL | 520/520 |
| HELD ETL | 520/520 |
| BvK and BvK+ ETL | 520/520 |

All four temperatures contain 130 completed simulations. The campaign comprises 40 experiments, 520 million integration steps, 2.6 µs of aggregate MD, 260,520 expected archived configurations and 255,320 fitted instantaneous BvK models. The local simulation directory occupies approximately 49 GB (`du -sh`); no raw trajectory snapshots remain. These data have not been identified with a published Zenodo record in this README.

The final `inventory_10_plexes.csv` records completion by simulation. The inventory checks native log markers, final timesteps, archive presence and nonzero size, NPZ readability, required thermodynamic fields and BvK sample counts. It does not rehash every trajectory archive or independently validate all fitted physical quantities. The archival ETL compares compressed contents with original files before deleting them.

### HELD 2.0 representation

The effective B2 model uses 22 BvK force-constant parameters through the fifth neighbor shell, with 20 independent parameters after the bulk acoustic sum rule. Reference positions and treatment of translational invariance depend on the defect type:

| System | Reference positions | Acoustic sum rule | Effective masses |
|---|---|---|---|
| Pristine | Ideal B2 | Bulk | Ni and Ti |
| Antisites | Thermal mean | Bulk | Sublattice virtual-crystal masses |
| Vacancies | Thermal mean | Exact local | Ni and Ti |

Vacancy fitting excludes missing sites and constructs local on-site force constants from occupied neighbors. Phonon calculations subsequently use an effective periodic B2 representation; they do not explicitly resolve vacancy-localized modes or the full defective-supercell spectrum. The reference and fixed occupation topology can become inadequate when defects migrate or local configurations change.

### BvK and BvK+ calculations

`models/HELD.py` performs the force-constant fitting; `models/BvK.py` evaluates the effective lattice dynamics using Phonopy. The default phonon supercell is 4 × 4 × 4 B2 cells and the thermodynamic mesh is 20 × 20 × 20. The dispersion path is Γ–X–M–Γ–R–X with an additional M–R segment, sampled at 201 points per segment.

- **BvK:** evaluate vibrational properties using the mean instantaneous force constants.
- **BvK+:** evaluate properties for each instantaneous force-constant model and average the resulting quantities.

Because frequencies and vibrational entropy are nonlinear functions of the force constants, these two operations need not commute. Frequencies at or below 0.0001 THz are excluded from harmonic thermodynamic sums without renormalizing the remaining modes; excluded and imaginary-mode fractions are retained as diagnostics. Ensemble dispersions and DOS describe distributions of effective harmonic spectra, not directly measured phonon lifetimes.

For thermodynamic comparisons, the approximate Helmholtz free energy is F = U_MD − T S_vib, using the MD mean total internal energy and harmonic vibrational entropy. This combines classical MD energy with quantum harmonic entropy and is not an exact thermodynamic integration or conventional static-energy quasi-harmonic calculation. Vacancy comparisons distinguish per-site from per-occupied-atom normalization. MD pressure provides an independent observable for checking volume derivatives of the estimated free energy, although both routes use the same trajectories.

### Execution and ETL

Activate the existing Python environment with NumPy, SciPy and Phonopy installed. The following commands illustrate the workflow for an existing pristine experiment in the macOS checkout:

```bash
python -u etl_experiment_held.py experiment000179
python -u etl_experiment_bvk.py experiment000179 --band --dos
python -u etl_experiment_lammps.py experiment000179 --gzip
```

For antisite systems, use the virtual-crystal mass model:

```bash
python -u etl_experiment_bvk.py experiment000211 --mass-model virtual_crystal --band --dos
```

These are historical examples, not instructions to regenerate completed simulations. HELD requires access to the trajectory data; extract archived snapshots temporarily if the archive reader cannot process them directly. Preserve the verified archive and avoid concurrent ETL in the same simulation directory.

| Output | Contents |
|---|---|
| `thermo.npz` | MD thermodynamic time series |
| `held.npz` | Instantaneous force constants and reference/model metadata |
| `bvk.npz` | Mean and ensemble vibrational properties, diagnostics, optional band and DOS data |
| `trajectory.tar.gz` | Archived MD configurations |
| `inventory_10_plexes.csv` | Campaign-wide completion inventory |

### Scientific analysis and limitations

The local `analysis_HELD/` workflow investigates pristine thermoelastic properties, reference configurations, vacancy local acoustic sum rules, Ti vacancy concentration dependence, vacancy migration and diffusion, effective migration activation energies and volumes, and vacancy–antisite conversion. The tracked subset of this directory is available in the repository; local generated results are not necessarily tracked.

The Ti vacancy calculations motivate examination of the reaction V_Ti ⇌ V_Ni + Ni_Ti, including persistent vacancy–antisite configurations. Migration statistics depend on the persistence criterion, finite observation time and site-assignment ambiguity. They should not automatically be interpreted as elementary transition-state rates. Static reaction energies, binding energies and NEB barriers remain future work.

The complementary antisite concentration series provides a separate test of structural disorder, force residuals, soft modes, ensemble entropy corrections and thermodynamic consistency. The systematic concentration analysis and quantitative applicability criteria for HELD remain in progress.

## Validation and performance (December 2026)

Cross-platform integration commit `e3caa4f` was tested with 13 Ni52Ti48 configurations at 600 K on both platforms. Initial and step-500 thermodynamic values agreed to reported precision for the 3.00 Å configuration; this is not full trajectory or bitwise reproducibility validation.

Two earlier 5 fs Jakar pilot jobs at 300 K, 20³ cells, 160 constitutional Ni antisites, 3.00 Å and four MPI ranks completed 20,000 steps with zero dangerous neighbor builds:

| Job | Ti vacancies | Atoms | Elapsed | Exit code |
|---|---:|---:|---|---|
| 503708 | 0 | 16000 | 00:46:07 | 0:0 |
| 503709 | 1 | 15999 | 00:46:04 | 0:0 |

The pilot ETL produced 41 records and a 3.3 KB NPZ for simulation000000, with a 17 MB trajectory archive and approximately 18 MB total directory size. Repeat ETL from the compressed log succeeded. These are historical pilot results, not the revised production protocol.

The first 5 fs production offload migrated 2,730 files (24,593,805,170 logical bytes; 22.90 GiB) in 12m 21s on December 8. Post-operation checks found 2,730 symbolic links, no broken links and 1,365 retained NPZ files. Individual destination checksums have not been independently re-audited after migration.

The revised 2.5 fs campaign concluded on December 23, 2026, at 09:13:29 MST, when the final 3% complementary-antisite plex passed archive comparison and SHA-256 verification. All 1,365 simulation directories in that plex were removed, and its 105 manifests retained. The final archive occupied approximately 19 GiB. All ten revised datasets were confirmed published in the Zenodo upload inventory.

### Jakar post-campaign baseline

| Metric | December 23, 2026 |
|---|---:|
| Filesystem objects under work | 5,559 |
| Work storage (`du -sh`) | 385M |
| Experiment manifests retained | 1,474 |
| Remaining simulation directories (earlier calculations) | 36 |
| Raw snapshots (earlier simulation000015) | 41 |
| Active SLURM jobs | 0 |

This baseline precedes the subsequent Git fast-forward to commit `6f5acf6`; repository synchronization can change storage and object counts. The remaining 36 simulation directories are not part of the revised production campaign. The campaign encountered numerical integration issues in the earlier 5 fs runs, file-count quota exhaustion, compute-node failures and upload interruptions. The revised workflow incorporates shorter timesteps, incremental ETL, failed-job recovery, node exclusions, verified uploads and complete-plex archival.

## Generated data and reproducibility

Simulation and experiment IDs are local to each checkout. Preserve machine provenance and resolve collisions when consolidating results. Git ignores generated simulation and experiment contents while retaining placeholders; inspect `.gitignore` and `git status` before committing generated DataFrames or symlink changes. Potential files are tracked; LAMMPS itself is not bundled. Monitor both byte and file-count quotas. Preserve manifests, parameters, seeds, initial structures, software versions and verified raw archives. Compression does not change the scientific protocol or snapshot frequency.

## Interatomic potential and acknowledgments

W.-S. Ko, B. Grabowski and J. Neugebauer, “Development and application of a Ni-Ti interatomic potential with high predictive accuracy of the martensitic phase transition,” *Physical Review B* **92**, 134107 (2015). [DOI](https://doi.org/10.1103/PhysRevB.92.134107) · [NIST Interatomic Potentials Repository](https://www.ctcms.nist.gov/potentials/entry/2015--Ko-W-S-Grabowski-B-Neugebauer-J--Ni-Ti/).

This research was supported by the US National Science Foundation award DMR-2213527. This research used resources of the National Energy Research Scientific Computing Center (NERSC), a US Department of Energy Office of Science User Facility located at Lawrence Berkeley National Laboratory that is operated under Contract No. DE-AC02-05CH11231, using NERSC Award BES-ERCAP18664. The revised production plexes documented here were executed on UTEP's Jakar HPC cluster.

For dataset citations, use the corresponding Zenodo record and its citation metadata. The published datasets are distributed under CC BY 4.0.
