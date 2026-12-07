"""
Global paths and computational platform configuration.
"""

import os
import platform
from pathlib import Path


# Computational backend

default_backend = (
    "mac" if platform.system() == "Darwin" else "jakar"
)

backend = os.environ.get("NITI_BACKEND", default_backend)

if backend not in ("mac", "jakar"):
    raise ValueError(f"Unsupported backend: {backend}")


# Repository paths

repo_path = Path(__file__).resolve().parent.parent

home_path = str(repo_path)

simulations_path = str(repo_path / "simulations") + "/"
executables_path = str(repo_path / "executables") + "/"
experiments_path = str(repo_path / "experiments") + "/"


# LAMMPS executable

executable = "lmp_mpi"

if backend == "mac":

    lammps_executable_path = (
        repo_path / "executables" / executable
    )

elif backend == "jakar":

    lammps_executable_path = Path(
        f"/work/{os.environ['USER']}/software/install/"
        "lammps-30Sep2026-gnu12-openmpi4/bin/lmp"
    )


# Potential files

other_files = [
    "NiTi.library.meam",
    "NiTi.meam",
]
