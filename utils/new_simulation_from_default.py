#!/usr/bin/env python

"""
Set up a new simulation and optionally execute or submit it.
"""

import subprocess
from pathlib import Path

from .config import backend, lammps_executable_path
from .dir_structure_utils import find_next_available_dir
from .write_input_from_default import write_input_from_default

from .write_run_sbatch_from_default import (
    write_run_sbatch_from_default_mac,
    write_run_sbatch_from_default_jakar_lammps,
)


def new_simulation_from_default(
    default,
    simulations_path,
    executables_path,
    executable,
    sim_params_dict,
    sbatch_options_dict,
    other_files=None,
    submit_job=True,
):

    if other_files is None:
        other_files = []

    simulations_path = Path(simulations_path).resolve()
    executables_path = Path(executables_path).resolve()

    # Identify the executable and potential files

    required_files = {
        executable: lammps_executable_path,
    }

    for filename in other_files:
        required_files[filename] = executables_path / filename

    # Verify that all required files exist

    for source in required_files.values():

        if not source.is_file():
            raise FileNotFoundError(source)

    # Create the simulation directory

    simulation_id = find_next_available_dir(
        "simulation",
        str(simulations_path) + "/",
    )

    simulation_path = simulations_path / simulation_id
    simulation_path.mkdir()

    # Create symbolic links

    for filename, source in required_files.items():

        destination = simulation_path / filename

        destination.symlink_to(source)

    # Generate the LAMMPS input and atomic structure

    write_input_from_default(
        default,
        str(simulation_path) + "/",
        **sim_params_dict,
    )

    # Select the computational backend

    if backend == "mac":

        write_run_sbatch_from_default_mac(
            simulation_path=str(simulation_path) + "/",
            executable=executable,
            **sbatch_options_dict,
        )

        command = ["bash", "./runc.sh"]

    elif backend == "jakar":

        write_run_sbatch_from_default_jakar_lammps(
            simulation_path=str(simulation_path) + "/",
            executable=executable,
            **sbatch_options_dict,
        )

        command = ["sbatch", "./runc.sbatch"]

    else:

        raise ValueError(
            f"Unknown computational backend: {backend}"
        )

    print(f"New simulation is in {simulation_path}")
    print(f"Computational backend: {backend}")

    # Execute locally or submit to SLURM

    if submit_job:

        subprocess.run(
            command,
            cwd=simulation_path,
            check=True,
        )

    return simulation_id
