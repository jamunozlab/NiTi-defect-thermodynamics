#!/usr/bin/env python

"""
This script is responsible for iterating over the variables that will be modified in an experiment,
creating a directory for each combination of interest with all the files necessary to run an individual
simulation in that directory, and submitting the job to the Slurm worload manager.

The user must provide code to modify the variables of interest in sim_params_dict and sbatch_options_dict,
as well as a description of the experiment. The function new_simulation_from_default should be called
once for each simulation. The script should be executed from the command line. 
"""

import argparse

from utils.new_simulation_from_default import new_simulation_from_default
from utils.dir_structure_utils import find_next_available_file
from utils.config import simulations_path, executables_path, executable, experiments_path, other_files
import utils.default_dictionaries as default_dictionaries

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
                    prog='new_experiment',
                    description='Create new experiment. User must provide the name of a dictionary' +
                                    'in default_dictionaries.py with input parameters and default values.',
                    epilog='')
    
    parser.add_argument('default_input_dictionary_name') # positional argument
    parser.add_argument('-t', '--test', action='store_false')  # on/off flag
    
    submit_job=False

    args = parser.parse_args()
    submit_job = args.test
    default_input_dictionary = getattr(
        default_dictionaries,
        args.default_input_dictionary_name
    )
    
    simulation_ids = []


    #### SCRIPT SHOULD BE BELOW ####

    # Birch-Murnaghan equation-of-state experiment.
    # Off-stoichiometric B2 Ni52Ti48.

    system_size = 20
    temperature = 600
    random_seed = 12347
    nproc = 2

    ni_fraction = 0.52

    lattice_parameters = [
        i / 100.0 for i in range(294, 307)
    ]

    total_atoms = 2 * system_size**3

    n_ni = round(ni_fraction * total_atoms)
    n_ti = total_atoms - n_ni

    n_constitutional_antisites = (
        n_ni - total_atoms // 2
    )

    atom_type_to_reduce = 2

    reduction_percentage = (
        n_constitutional_antisites + 0.5
    ) / total_atoms

    assert len(lattice_parameters) == 13
    assert n_ni + n_ti == total_atoms
    assert n_ni == 8320
    assert n_ti == 7680
    assert n_constitutional_antisites == 320
    assert int(
        total_atoms * reduction_percentage
    ) == n_constitutional_antisites

    experiment_description = (
        "NiTi LAMMPS Birch-Murnaghan EOS experiment\n"
        "Purpose: Energy-volume and pressure-volume analysis\n"
        "Structure: B2 NiTi with constitutional Ni antisites\n"
        "Composition: Ni52Ti48\n"
        f"Temperature: {temperature} K\n"
        f"System size: {system_size} x "
        f"{system_size} x {system_size}\n"
        f"Total atoms: {total_atoms}\n"
        f"Ni atoms: {n_ni}\n"
        f"Ti atoms: {n_ti}\n"
        "Boundary conditions: Periodic\n"
        "Lattice parameters (Angstrom): "
        + ", ".join(f"{a:.2f}" for a in lattice_parameters)
        + "\n"
        "Lattice parameter increment: 0.01 Angstrom\n"
        f"Constitutional Ni antisites: "
        f"{n_constitutional_antisites}\n"
        "Constitutional Ti antisites: 0\n"
        f"Constitutional antisite fraction: "
        f"{100 * n_constitutional_antisites / total_atoms:.2f}%\n"
        "No complementary antisites\n"
        "No vacancies\n"
        f"Random seed: {random_seed}\n"
        f"MPI processes per simulation: {nproc}\n"
        f"Default input dictionary: "
        f"{args.default_input_dictionary_name}\n"
        f"Number of simulations: {len(lattice_parameters)}\n"
    )

    for lattice_parameter in lattice_parameters:

        sim_params_dict = {
            "temperature": temperature,
            "lattice_parameter": lattice_parameter,
            "system_size": system_size,
            "atom_type_to_reduce": atom_type_to_reduce,
            "reduction_percentage": reduction_percentage,
            "defect_percentage": 0.0,
            "atom_type_to_remove": 1,
            "vacancy_percentage": 0.0,
            "random_seed": random_seed,
        }

        sbatch_options_dict = {
            "nproc": nproc,
        }

        print(
            f"Creating Ni52Ti48 simulation: "
            f"T = {temperature} K, "
            f"a = {lattice_parameter:.2f} Angstrom, "
            f"N = {total_atoms}, "
            f"Ni = {n_ni}, "
            f"Ti = {n_ti}, "
            f"Ni antisites = {n_constitutional_antisites}, "
            f"seed = {random_seed}"
        )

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

    assert len(simulation_ids) == len(lattice_parameters)

    experiment_id = find_next_available_file(
        "experiment", experiments_path
    )

    #### SCRIPT SHOULD BE ABOVE ####


    lines = experiment_description + str('\n')
    for simulation_id in simulation_ids:
        lines = lines + simulation_id + str('\n')

    with open(experiments_path + experiment_id, "w") as f:
        f.writelines(lines)
    
    print(experiment_id)
    print(simulation_ids)
    
