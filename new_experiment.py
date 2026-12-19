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

    temperatures = [300, 400, 500, 600]

    lattice_parameters = [
        round(2.94 + 0.01 * i, 2)
        for i in range(13)
    ]

    sbatch_options_dict = {
        "nproc": 2,
    }

    for temperature in temperatures:

        simulation_ids = []

        experiment_description = (
            f"B2 NiTi, 0.5% Ti vacancies (10 vacancies), "
            f"T = {temperature} K, "
            f"10x10x10, 5 ns, seed 12345, "
            f"a = 2.94-3.06 A"
        )

        for lattice_parameter in lattice_parameters:

            sim_params_dict = {
                "system_size": 10,
                "lattice_parameter": lattice_parameter,
                "temperature": temperature,
                "random_seed": 12345,
                "timestep": 0.005,
                "ntimesteps": 1_000_000,
                "logstep": 1000,
                "dumpstep": 2000,
                "tdamp": 0.5,
                "reduction_percentage": 0.0,
                "defect_percentage": 0.0,
                "atom_type_to_remove": 2,
                "vacancy_percentage": 1.0,
            }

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

        experiment_id = find_next_available_file(
            "experiment", experiments_path
        )

        with open(
            experiments_path + experiment_id, "w"
        ) as f:
            f.write(experiment_description + "\n")
            for simulation_id in simulation_ids:
                f.write(simulation_id + "\n")

        print(f"Created {experiment_id}")

    raise SystemExit(0)

    #### SCRIPT SHOULD BE ABOVE ####


    lines = experiment_description + str('\n')
    for simulation_id in simulation_ids:
        lines = lines + simulation_id + str('\n')

    with open(experiments_path + experiment_id, "w") as f:
        f.writelines(lines)
    
    print(experiment_id)
    print(simulation_ids)
    
