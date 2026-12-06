"""Experiment-level LAMMPS thermodynamics and Birch–Murnaghan EOS fitting.

Place this file in models/bm_eos.py and import with:
    from models.bm_eos import LammpsExperiment

The class reads existing thermo.npz archives; it does not run LAMMPS or
modify simulation data. The EOS fit uses time-averaged *internal energies*
from fixed-volume NVT simulations, not Helmholtz free energies.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


class LammpsExperiment:
    """Load thermo.npz files for an experiment and analyze its energy EOS."""

    COLUMNS = ("Step", "Temp", "TotEng", "Press")
    OPTIONAL_COLUMNS = ("PotEng", "KinEng")

    EV_PER_A3_TO_GPA = 160.21766208
    KB_EV_PER_K = 8.617333262e-5

    def __init__(self, experiment_name, repo_root=".", npz_filename="thermo.npz"):
        self.experiment_name = experiment_name
        self.repo_root = Path(repo_root).expanduser().resolve()
        self.npz_filename = npz_filename
        self.df = self._load_data()
        self.bm_data = None
        self.bm_fit = None
        self.pressure_data = None
        self.pressure_fit = None

    def _load_data(self):
        experiment_file = self.repo_root / "experiments" / self.experiment_name
        if not experiment_file.is_file():
            raise FileNotFoundError(f"Experiment not found: {experiment_file}")

        simulation_names = [
            line.strip()
            for line in experiment_file.read_text().splitlines()
            if line.strip().startswith("simulation")
        ]

        frames = []
        for simulation_name in simulation_names:
            archive = self.repo_root / "simulations" / simulation_name / self.npz_filename
            if not archive.is_file():
                print(f"WARNING: Missing archive, skipping {simulation_name}: {archive}")
                continue

            with np.load(archive) as data:
                missing = [key for key in self.COLUMNS if key not in data.files]
                if missing:
                    print(f"WARNING: Missing {missing}, skipping {simulation_name}")
                    continue
                columns = {key: np.asarray(data[key]) for key in self.COLUMNS}

                for key in self.OPTIONAL_COLUMNS:
                    if key in data.files:
                        columns[key] = np.asarray(data[key])

            if len({len(values) for values in columns.values()}) != 1:
                print(f"WARNING: Inconsistent array lengths, skipping {simulation_name}")
                continue

            frame = pd.DataFrame(columns)
            frame.insert(0, "simulation_id", simulation_name)
            frames.append(frame)

        if not frames:
            raise ValueError(
                f"No valid {self.npz_filename} archives found for {self.experiment_name}"
            )
        return pd.concat(frames, ignore_index=True)

    def plot(self, quantity="Temp", simulation_ids=None, ax=None):
        """Plot a thermo quantity versus Step for one or all simulations."""
        if quantity not in ("Temp", "TotEng", "Press"):
            raise ValueError("quantity must be 'Temp', 'TotEng', or 'Press'")

        if simulation_ids is None:
            selected = self.df
        else:
            if isinstance(simulation_ids, str):
                simulation_ids = [simulation_ids]
            selected = self.df[self.df["simulation_id"].isin(simulation_ids)]
            if selected.empty:
                raise ValueError("No data for the requested simulation IDs")

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5))
        for simulation_id, group in selected.groupby("simulation_id", sort=False):
            group = group.sort_values("Step")
            ax.plot(group["Step"], group[quantity], label=simulation_id)

        units = {"Temp": "K", "TotEng": "eV", "Press": "bar"}
        ax.set_xlabel("Step")
        ax.set_ylabel(f"{quantity} ({units[quantity]})")
        ax.set_title(f"{self.experiment_name}: {quantity}")
        ax.legend()
        ax.grid(alpha=0.25)
        plt.tight_layout()
        return ax

    @staticmethod
    def _birch_murnaghan(V, E0, V0, B0, B0_prime):
        """Third-order Birch–Murnaghan energy EOS; V in Å³/atom, E in eV/atom."""
        eta = (V0 / np.asarray(V, dtype=float)) ** (2.0 / 3.0)
        return E0 + 9.0 * V0 * B0 / 16.0 * (
            (eta - 1.0) ** 3 * B0_prime
            + (eta - 1.0) ** 2 * (6.0 - 4.0 * eta)
        )

    def fit_birch_murnaghan(
        self,
        discard_fraction=0.5,
        energy="TotEng",
        temperature=None,
    ):
        """Fit per-atom mean late-time NVT energies to third-order BM.

        Supported energy estimators:
            TotEng: measured total energy.
            PotEng: measured potential energy.
            InternalEng: potential energy plus analytical kinetic energy.

        Requires pristine cubic B2 supercells.
        """

        if not 0 <= discard_fraction < 1:
            raise ValueError("discard_fraction must be in [0, 1)")

        valid_energies = ("TotEng", "PotEng", "InternalEng")

        if energy not in valid_energies:
            raise ValueError(
                f"energy must be one of {valid_energies}"
            )

        if energy == "InternalEng":
            if temperature is None:
                raise ValueError(
                    "Specify the target temperature for InternalEng"
                )

            if not np.isfinite(temperature) or temperature < 0:
                raise ValueError("Invalid temperature")

        rows = []

        for sim_id, group in self.df.groupby(
            "simulation_id", sort=False
        ):

            # Read simulation geometry.

            path = (
                self.repo_root / "simulations"
                / sim_id / "atoms_positions.data"
            )

            if not path.is_file():
                raise FileNotFoundError(path)

            natoms = None
            box = {}

            with path.open() as f:
                for line in f:

                    parts = line.split()

                    if len(parts) >= 2 and parts[1] == "atoms":
                        natoms = int(parts[0])

                    if (
                        len(parts) >= 4
                        and parts[2] in ("xlo", "ylo", "zlo")
                    ):
                        box[parts[2][0]] = (
                            float(parts[1]) - float(parts[0])
                        )

                    if natoms is not None and len(box) == 3:
                        break

            if natoms is None or len(box) != 3:
                raise ValueError(
                    f"Cannot read atom count/box from {path}"
                )

            if not np.allclose(
                list(box.values()), list(box.values())[0]
            ):
                raise ValueError(
                    f"Noncubic simulation box: {sim_id}"
                )

            ncell = round((natoms / 2.0)**(1.0 / 3.0))

            if 2 * ncell**3 != natoms:
                raise ValueError(
                    f"Expected pristine B2 atom count "
                    f"for {sim_id}: {natoms}"
                )

            a = box["x"] / ncell
            V = a**3 / 2.0

            # Select the late-time portion of the trajectory.

            group = group.sort_values("Step")

            first = int(
                np.floor(len(group) * discard_fraction)
            )

            late = group.iloc[first:]

            if len(late) < 2:
                raise ValueError(
                    f"Insufficient thermo samples for {sim_id}"
                )

            # Select the energy estimator.

            source = (
                "PotEng" if energy == "InternalEng" else energy
            )

            if source not in late.columns:
                raise ValueError(
                    f"{source} is unavailable for {sim_id}"
                )

            energy_samples = late[source].to_numpy(dtype=float)

            if not np.all(np.isfinite(energy_samples)):
                raise ValueError(
                    f"Missing or invalid {source} data for {sim_id}"
                )

            # Analytical kinetic-energy contribution.

            kinetic_correction = 0.0

            if energy == "InternalEng":
                kinetic_correction = (
                    1.5 * (natoms - 1)
                    * self.KB_EV_PER_K
                    * temperature
                )

            rows.append({
                "simulation_id": sim_id,
                "a": a,
                "V": V,
                "E": (
                    energy_samples.mean() + kinetic_correction
                ) / natoms,
                "E_std": energy_samples.std(ddof=1) / natoms,
                "T_mean": late["Temp"].mean(),
                "n_samples": len(late),
            })

        # Construct energy-volume dataset.

        points = (
            pd.DataFrame(rows)
            .sort_values("V")
            .reset_index(drop=True)
        )

        if len(points) < 4 or points["V"].nunique() < 4:
            raise ValueError(
                "At least four distinct volumes are required"
            )

        V = points["V"].to_numpy()
        E = points["E"].to_numpy()

        # Initial estimates for the BM parameters.

        imin = int(np.argmin(E))
        quad = np.polyfit(V, E, 2)

        B_guess = max(
            2.0 * quad[0] * V[imin], 0.01
        )

        p0 = [
            E[imin],
            V[imin],
            B_guess,
            4.0,
        ]

        bounds = (
            [-np.inf, V.min()*0.8, 1e-8, 0.0],
            [np.inf, V.max()*1.2, np.inf, 12.0],
        )

        # Third-order Birch-Murnaghan fit.

        popt, pcov = curve_fit(
            self._birch_murnaghan,
            V,
            E,
            p0=p0,
            bounds=bounds,
            maxfev=30000,
        )

        E0, V0, B0, B0_prime = popt

        self.bm_data = points

        self.bm_fit = {
            "E0_eV_per_atom": E0,
            "V0_A3_per_atom": V0,
            "a0_A": (2.0 * V0)**(1.0 / 3.0),
            "B0_eV_per_A3": B0,
            "B0_GPa": B0 * self.EV_PER_A3_TO_GPA,
            "B0_prime": B0_prime,
            "parameters": popt,
            "covariance": pcov,
            "discard_fraction": discard_fraction,
            "energy": energy,
            "temperature": temperature,
        }

        print(f"Energy estimator: {energy}")

        print(
            "Equilibrium lattice parameter (energy minimum): "
            f"{self.bm_fit['a0_A']:.5f} Å"
        )

        print(
            f"Bulk modulus: {self.bm_fit['B0_GPa']:.3f} GPa"
        )

        print(f"B0' = {B0_prime:.3f}")

        return self.bm_fit

    def plot_birch_murnaghan(self, ax=None):
        """Plot mean per-atom energies and fitted Birch–Murnaghan curve."""
        if self.bm_fit is None:
            raise ValueError("Call fit_birch_murnaghan() first")
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5))
        points = self.bm_data
        V = points["V"].to_numpy()
        dense = np.linspace(V.min(), V.max(), 500)
        ax.scatter(V, points["E"], s=30, label="NVT mean energy", zorder=3)
        ax.plot(dense, self._birch_murnaghan(dense, *self.bm_fit["parameters"]),
                label="3rd-order Birch–Murnaghan")
        ax.axvline(self.bm_fit["V0_A3_per_atom"], linestyle="--", alpha=0.6)
        ax.set_xlabel(r"Volume per atom ($\mathrm{\AA}^3$)")

        energy_labels = {
            "TotEng": "Mean total energy (eV/atom)",
            "PotEng": "Mean potential energy (eV/atom)",
            "InternalEng": "Internal energy (eV/atom)",
        }

        ax.set_ylabel(
            energy_labels[self.bm_fit.get("energy", "TotEng")]
        )

        ax.set_ylabel("Mean total energy (eV/atom)")
        ax.set_title(f"{self.experiment_name}: Birch–Murnaghan EOS")
        ax.legend()
        ax.grid(alpha=0.25)
        plt.tight_layout()
        return ax

    @staticmethod
    def _birch_murnaghan_pressure(V, V0, B0, B0_prime):
        """Third-order Birch-Murnaghan pressure EOS.

        V, V0 : Angstrom^3/atom
        B0    : GPa
        P     : GPa
        """
        eta = (V0 / np.asarray(V, dtype=float)) ** (2.0 / 3.0)

        return (
            1.5 * B0
            * (eta**3.5 - eta**2.5)
            * (1.0 + 0.75 * (B0_prime - 4.0) * (eta - 1.0))
        )

    def fit_birch_murnaghan_pressure(
        self,
        discard_fraction=0.5,
    ):
        """Fit mean late-time NVT pressures to third-order BM.

        Volumes are expressed in Angstrom^3/atom.
        Pressures and bulk moduli are expressed in GPa.

        Requires pristine cubic B2 supercells.
        """

        if not 0 <= discard_fraction < 1:
            raise ValueError(
                "discard_fraction must be in [0, 1)"
            )

        rows = []

        for sim_id, group in self.df.groupby(
            "simulation_id", sort=False
        ):

            # Read simulation geometry.

            path = (
                self.repo_root / "simulations"
                / sim_id / "atoms_positions.data"
            )

            if not path.is_file():
                raise FileNotFoundError(path)

            natoms = None
            box = {}

            with path.open() as f:
                for line in f:

                    parts = line.split()

                    if len(parts) >= 2 and parts[1] == "atoms":
                        natoms = int(parts[0])

                    if (
                        len(parts) >= 4
                        and parts[2] in ("xlo", "ylo", "zlo")
                    ):
                        box[parts[2][0]] = (
                            float(parts[1]) - float(parts[0])
                        )

                    if natoms is not None and len(box) == 3:
                        break

            if natoms is None or len(box) != 3:
                raise ValueError(
                    f"Cannot read atom count/box from {path}"
                )

            if not np.allclose(
                list(box.values()), list(box.values())[0]
            ):
                raise ValueError(
                    f"Noncubic simulation box: {sim_id}"
                )

            ncell = round((natoms / 2.0)**(1.0 / 3.0))

            if 2 * ncell**3 != natoms:
                raise ValueError(
                    f"Expected pristine B2 atom count "
                    f"for {sim_id}: {natoms}"
                )

            a = box["x"] / ncell
            V = a**3 / 2.0

            # Select late-time thermodynamic data.

            group = group.sort_values("Step")

            first = int(
                np.floor(len(group) * discard_fraction)
            )

            late = group.iloc[first:]

            if len(late) < 2:
                raise ValueError(
                    f"Insufficient thermo samples for {sim_id}"
                )

            # Convert pressure from bar to GPa.

            pressure_samples = (
                late["Press"].to_numpy(dtype=float) * 1.0e-4
            )

            if not np.all(np.isfinite(pressure_samples)):
                raise ValueError(
                    f"Invalid pressure data for {sim_id}"
                )

            rows.append({
                "simulation_id": sim_id,
                "a": a,
                "V": V,
                "P": pressure_samples.mean(),
                "P_std": pressure_samples.std(ddof=1),
                "T_mean": late["Temp"].mean(),
                "n_samples": len(late),
            })

        # Construct pressure-volume dataset.

        points = (
            pd.DataFrame(rows)
            .sort_values("V")
            .reset_index(drop=True)
        )

        if len(points) < 4 or points["V"].nunique() < 4:
            raise ValueError(
                "At least four distinct volumes are required"
            )

        V = points["V"].to_numpy()
        P = points["P"].to_numpy()

        # Initial parameter estimates from a linear fit.

        slope, intercept = np.polyfit(V, P, 1)

        if slope < 0:

            V0_guess = -intercept / slope

            V0_guess = np.clip(
                V0_guess, V.min(), V.max()
            )

        else:

            V0_guess = V[np.argmin(np.abs(P))]

        B_guess = max(
            -V0_guess * slope, 1.0
        )

        p0 = [
            V0_guess,
            B_guess,
            4.0,
        ]

        bounds = (
            [V.min()*0.8, 1e-8, 0.0],
            [V.max()*1.2, np.inf, 12.0],
        )

        # Third-order Birch-Murnaghan pressure fit.

        popt, pcov = curve_fit(
            self._birch_murnaghan_pressure,
            V,
            P,
            p0=p0,
            bounds=bounds,
            maxfev=30000,
        )

        V0, B0, B0_prime = popt

        # Calculate residuals.

        P_fit = self._birch_murnaghan_pressure(
            V, *popt
        )

        points["P_fit"] = P_fit
        points["P_residual"] = P - P_fit

        rmse = np.sqrt(
            np.mean((P - P_fit)**2)
        )

        self.bm_pressure_data = points

        self.bm_pressure_fit = {
            "V0_A3_per_atom": V0,
            "a0_A": (2.0 * V0)**(1.0 / 3.0),
            "B0_GPa": B0,
            "B0_eV_per_A3": (
                B0 / self.EV_PER_A3_TO_GPA
            ),
            "B0_prime": B0_prime,
            "RMSE_GPa": rmse,
            "parameters": popt,
            "covariance": pcov,
            "discard_fraction": discard_fraction,
        }

        print("Pressure-based Birch-Murnaghan fit")

        print(
            f"Equilibrium lattice parameter: "
            f"{self.bm_pressure_fit['a0_A']:.5f} Å"
        )

        print(
            f"Isothermal bulk modulus: {B0:.3f} GPa"
        )

        print(f"B0' = {B0_prime:.3f}")

        print(f"RMSE = {rmse:.5f} GPa")

        if not V.min() <= V0 <= V.max():
            print(
                "Warning: equilibrium volume is outside "
                "the sampled volume range."
            )

        return self.bm_pressure_fit

    def fit_pressure_eos(self, discard_fraction=0.5):
        """Fit mean NVT pressures to a third-order BM EOS.

        Returns the zero-pressure equilibrium lattice parameter,
        isothermal bulk modulus, and pressure derivative.

        LAMMPS pressure in metal units is converted from bar to GPa.
        """

        if not 0 <= discard_fraction < 1:
            raise ValueError("discard_fraction must be in [0, 1)")

        rows = []

        for sim_id, group in self.df.groupby(
            "simulation_id", sort=False
        ):
            path = (
                self.repo_root
                / "simulations"
                / sim_id
                / "atoms_positions.data"
            )

            if not path.is_file():
                raise FileNotFoundError(path)

            natoms = None
            box = {}

            with path.open() as f:
                for line in f:
                    parts = line.split()

                    if len(parts) >= 2 and parts[1] == "atoms":
                        natoms = int(parts[0])

                    if (
                        len(parts) >= 4
                        and parts[2] in ("xlo", "ylo", "zlo")
                    ):
                        box[parts[2][0]] = (
                            float(parts[1]) - float(parts[0])
                        )

                    if natoms is not None and len(box) == 3:
                        break

            if natoms is None or len(box) != 3:
                raise ValueError(
                    f"Cannot read atom count/box from {path}"
                )

            if not np.allclose(
                list(box.values()), list(box.values())[0]
            ):
                raise ValueError(
                    f"Noncubic simulation box: {sim_id}"
                )

            # Pristine B2: two atoms per cubic unit cell.
            ncell = round((natoms / 2.0) ** (1.0 / 3.0))

            if 2 * ncell**3 != natoms:
                raise ValueError(
                    f"Expected pristine B2 atom count: {sim_id}"
                )

            a = box["x"] / ncell

            # Volume per atom.
            V = a**3 / 2.0

            # Discard equilibration.
            group = group.sort_values("Step")
            first = int(np.floor(len(group) * discard_fraction))
            late = group.iloc[first:]

            # Convert pressure from bar to GPa.
            P = late["Press"].mean() * 1.0e-4
            P_std = late["Press"].std(ddof=1) * 1.0e-4

            rows.append({
                "simulation_id": sim_id,
                "a": a,
                "V": V,
                "P": P,
                "P_std": P_std,
                "T": late["Temp"].mean(),
                "n_samples": len(late),
            })

        points = (
            pd.DataFrame(rows)
            .sort_values("V")
            .reset_index(drop=True)
        )

        if points["V"].nunique() < 4:
            raise ValueError(
                "At least four distinct volumes are required"
            )

        V = points["V"].to_numpy()
        P = points["P"].to_numpy()

        # Initial estimate of equilibrium volume:
        # volume with pressure closest to zero.
        i0 = np.argmin(np.abs(P))
        V0_guess = V[i0]

        # Initial estimate of bulk modulus from pressure slope.
        slope, intercept = np.polyfit(V, P, 1)
        B0_guess = max(-V0_guess * slope, 1.0)

        p0 = [V0_guess, B0_guess, 4.0]

        bounds = (
            [V.min() * 0.8, 1.0e-8, 0.0],
            [V.max() * 1.2, np.inf, 12.0],
        )

        popt, pcov = curve_fit(
            self._birch_murnaghan_pressure,
            V,
            P,
            p0=p0,
            bounds=bounds,
            maxfev=30000,
        )

        V0, B0, B0_prime = popt
        V0_std, B0_std, B0_prime_std = np.sqrt(
            np.diag(pcov)
        )

        a0 = (2.0 * V0) ** (1.0 / 3.0)
        a0_std = a0 * V0_std / (3.0 * V0)

        P_fit = self._birch_murnaghan_pressure(V, *popt)
        residuals = P - P_fit

        self.pressure_data = points

        self.pressure_fit = {
            "V0_A3_per_atom": V0,
            "V0_std_A3_per_atom": V0_std,
            "a0_A": a0,
            "a0_std_A": a0_std,
            "B0_GPa": B0,
            "B0_std_GPa": B0_std,
            "B0_prime": B0_prime,
            "B0_prime_std": B0_prime_std,
            "RMSE_GPa": np.sqrt(np.mean(residuals**2)),
            "parameters": popt,
            "covariance": pcov,
            "discard_fraction": discard_fraction,
        }

        if not P.min() <= 0.0 <= P.max():
            print(
                "WARNING: The sampled pressures do not bracket "
                "zero pressure."
            )

        print(
            f"Equilibrium lattice parameter: "
            f"{a0:.5f} +/- {a0_std:.5f} Å"
        )

        print(
            f"Isothermal bulk modulus: "
            f"{B0:.3f} +/- {B0_std:.3f} GPa"
        )

        print(
            f"B0' = {B0_prime:.3f} "
            f"+/- {B0_prime_std:.3f}"
        )

        print(
            f"Pressure RMSE: "
            f"{self.pressure_fit['RMSE_GPa']:.4f} GPa"
        )

        return self.pressure_fit

    def plot_pressure_eos(self, ax=None, show_std=False):
        """Plot mean MD pressures and fitted pressure EOS."""

        if getattr(self, "pressure_fit", None) is None:
            raise ValueError("Call fit_pressure_eos() first")

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 5))

        points = self.pressure_data

        V = points["V"].to_numpy()
        P = points["P"].to_numpy()

        dense = np.linspace(V.min(), V.max(), 500)

        if show_std:
            ax.errorbar(
                V,
                P,
                yerr=points["P_std"],
                fmt="o",
                capsize=3,
                label="NVT mean pressure",
                zorder=3,
            )
        else:
            ax.scatter(
                V,
                P,
                s=30,
                label="NVT mean pressure",
                zorder=3,
            )

        ax.plot(
            dense,
            self._birch_murnaghan_pressure(
                dense, *self.pressure_fit["parameters"]
            ),
            label="3rd-order Birch-Murnaghan",
        )

        ax.axhline(
            0.0,
            color="gray",
            linestyle="--",
            alpha=0.6,
        )

        ax.axvline(
            self.pressure_fit["V0_A3_per_atom"],
            color="gray",
            linestyle="--",
            alpha=0.6,
        )

        ax.set_xlabel(r"Volume per atom ($\mathrm{\AA}^3$)")
        ax.set_ylabel("Pressure (GPa)")
        ax.set_title(
            f"{self.experiment_name}: Pressure EOS"
        )

        ax.legend()
        ax.grid(alpha=0.25)

        plt.tight_layout()

        return ax


    def plot_birch_murnaghan_pressure(self, ax=None):

        if (
            self.bm_pressure_data is None
            or self.bm_pressure_fit is None
        ):
            raise RuntimeError(
                "Run fit_birch_murnaghan_pressure() first"
            )

        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 5))

        points = self.bm_pressure_data
        fit = self.bm_pressure_fit

        V = points["V"].to_numpy()
        P = points["P"].to_numpy()

        V_dense = np.linspace(
            V.min(), V.max(), 300
        )

        P_dense = self._birch_murnaghan_pressure(
            V_dense,
            *fit["parameters"],
        )

        ax.scatter(
            V, P,
            label="MD mean pressure",
            zorder=3,
        )

        ax.plot(
            V_dense,
            P_dense,
            label="Birch-Murnaghan fit",
        )

        ax.axhline(
            0.0,
            color="gray",
            linestyle="--",
            linewidth=1,
        )

        ax.axvline(
            fit["V0_A3_per_atom"],
            color="gray",
            linestyle=":",
            linewidth=1,
            label=r"$V_0$",
        )

        ax.set_xlabel(
            r"Volume per atom ($\mathrm{\AA^3}$)"
        )

        ax.set_ylabel("Pressure (GPa)")

        ax.legend()

        return ax

    @staticmethod
    def mjs_debye_temperature(
        a0_A,
        B0_GPa,
        ni_fraction,
        p=0.617,
    ):
        """Calculate the MJS Debye temperature in Kelvin.

        Parameters
        ----------
        a0_A : float
            Equilibrium lattice parameter in Angstrom.
        B0_GPa : float
            Bulk modulus in GPa.
        ni_fraction : float
            Atomic fraction of Ni, between 0 and 1.
        p : float
            MJS empirical prefactor.
        """

        from scipy.constants import hbar, Boltzmann
        from scipy.constants import atomic_mass

        if not 0 <= ni_fraction <= 1:
            raise ValueError("Invalid Ni atomic fraction")

        if not np.all(np.isfinite([a0_A, B0_GPa, p])):
            raise ValueError("Nonfinite MJS parameters")

        if a0_A <= 0 or B0_GPa <= 0 or p <= 0:
            raise ValueError("MJS parameters must be positive")

        # Atomic masses in kg.
        m_Ni = 58.6934 * atomic_mass
        m_Ti = 47.867 * atomic_mass

        # Composition-weighted atomic mass.
        m_avg = (
            ni_fraction * m_Ni
            + (1.0 - ni_fraction) * m_Ti
        )

        # Convert EOS parameters to SI units.
        a0 = a0_A * 1.0e-10
        B0 = B0_GPa * 1.0e9

        # Wigner-Seitz radius in meters.
        r0 = a0 * (3.0 / (8.0 * np.pi))**(1.0 / 3.0)

        # Moruzzi-Janak-Schwarz Debye temperature.
        theta = (
            hbar * p / Boltzmann
            * (6.0 * np.pi**2)**(1.0 / 3.0)
            * (4.0 * np.pi / 3.0)**(1.0 / 6.0)
            * np.sqrt(B0 * r0 / m_avg)
        )

        return float(theta)

    @staticmethod
    def debye_function(x):
        """Evaluate the third-order Debye function D_3(x)."""

        from scipy.integrate import quad

        x = float(x)

        if not np.isfinite(x) or x < 0:
            raise ValueError("Invalid Debye function argument")

        if x == 0:
            return 1.0

        # High-temperature expansion.
        if x < 1.0e-4:
            return 1.0 - 3.0*x/8.0 + x**2/20.0

        # Low-temperature asymptotic limit.
        if x > 100.0:
            return np.pi**4 / (5.0 * x**3)

        def integrand(t):

            if t == 0:
                return 0.0

            return t**3 / np.expm1(t)

        integral, _ = quad(
            integrand,
            0.0,
            x,
            epsabs=1.0e-12,
            epsrel=1.0e-12,
        )

        return 3.0 * integral / x**3

    @staticmethod
    def mjs_vibrational_entropy(theta, temperature):
        """Calculate MJS vibrational entropy in kB/atom."""

        if not np.isfinite(theta) or theta <= 0:
            raise ValueError("Invalid Debye temperature")

        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError("Invalid temperature")

        if temperature == 0:
            return 0.0

        x = theta / temperature

        D = LammpsExperiment.debye_function(x)

        S_vib = (
            4.0 * D
            - 3.0 * np.log(-np.expm1(-x))
        )

        return float(S_vib)

    def calculate_mjs(
        self,
        ni_fraction,
        temperature,
        method="Pressure",
        p=0.617,
    ):
        """Calculate MJS properties from an existing EOS fit."""

        from scipy.constants import Boltzmann, electron_volt

        if method == "Internal energy":

            fit = self.bm_fit

        elif method == "Pressure":

            fit = self.bm_pressure_fit

        else:

            raise ValueError(
                "method must be 'Internal energy' or 'Pressure'"
            )

        if fit is None:
            raise ValueError(
                "The requested EOS must be fitted first"
            )

        a0 = fit["a0_A"]
        B0 = fit["B0_GPa"]

        theta = self.mjs_debye_temperature(
            a0_A=a0,
            B0_GPa=B0,
            ni_fraction=ni_fraction,
            p=p,
        )

        S_vib = self.mjs_vibrational_entropy(
            theta,
            temperature,
        )

        return {
            "method": method,
            "Ni_at_pct": 100.0 * ni_fraction,
            "temperature": temperature,
            "a0_A": a0,
            "B0_GPa": B0,
            "Theta_MJS_K": theta,
            "S_vib_kB_per_atom": S_vib,
            "S_vib_eV_per_K_per_atom": (
                S_vib * Boltzmann / electron_volt
            ),
            "TS_vib_eV_per_atom": (
                temperature * S_vib
                * Boltzmann / electron_volt
            ),
            "MJS_prefactor": p,
        }

