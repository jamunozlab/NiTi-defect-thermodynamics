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

    from new_experiment_plex import make_atom_types

    # Timestep convergence experiment.
    # Equiatomic B2 NiTi with 0%, 1%, and 2%
    # complementary antisite pairs.

    system_size = 20
    temperature = 600
    random_seed = 12347
    lattice_parameter = 3.00
    nproc = 12

    # CHANGE THIS VALUE FOR EACH EXPERIMENT:
    # 0.0050, 0.0025, 0.0010, 0.0005 ps

    timestep = 0.001

    simulation_time = 100.0  # ps
    thermo_interval = 0.1   # ps
    tdamp = 0.5            # ps
    dump_interval = 2.5      # ps

    ntimesteps = round(simulation_time / timestep)
    logstep = round(thermo_interval / timestep)
    dumpstep = round(dump_interval / timestep)

    antisite_pair_percentages = [0.0, 1.0, 2.0]

    total_atoms = 2 * system_size**3
    n_ni = total_atoms // 2
    n_ti = total_atoms // 2

    experiment_description = (
        f"Trajectory dump interval: {dump_interval} ps\n"
        f"Trajectory dump interval in steps: {dumpstep}\n"
        "NiTi LAMMPS timestep convergence experiment\n"
        "Purpose: Investigate temperature control and "
        "numerical stability\n"
        "Structure: B2 NiTi with complementary antisites\n"
        "Composition: Ni50Ti50\n"
        f"Temperature: {temperature} K\n"
        f"Lattice parameter: {lattice_parameter:.2f} Angstrom\n"
        f"System size: {system_size} x "
        f"{system_size} x {system_size}\n"
        f"Total atoms: {total_atoms}\n"
        f"Ni atoms: {n_ni}\n"
        f"Ti atoms: {n_ti}\n"
        "Boundary conditions: Periodic\n"
        "Complementary antisite pair percentages: "
        + ", ".join(
            f"{p:g}" for p in antisite_pair_percentages
        )
        + "\n"
        "No constitutional antisites\n"
        "No vacancies\n"
        f"Timestep: {timestep} ps\n"
        f"Number of timesteps: {ntimesteps}\n"
        f"Simulation duration: {simulation_time} ps\n"
        f"Thermostat damping: {tdamp} ps\n"
        f"Thermo interval: {thermo_interval} ps\n"
        f"Thermo interval in steps: {logstep}\n"
        f"Random seed: {random_seed}\n"
        f"MPI processes per simulation: {nproc}\n"
        f"Default input dictionary: "
        f"{args.default_input_dictionary_name}\n"
        f"Number of simulations: "
        f"{len(antisite_pair_percentages)}\n"
    )

    for pair_percentage in antisite_pair_percentages:

        (
            atom_types,
            delta,
            atom_type_to_reduce,
            reduction_percentage,
            n_pairs,
        ) = make_atom_types(
            system_size=system_size,
            ni_percent=50.0,
            seed=random_seed,
            pair_fraction=pair_percentage / 100.0,
        )

        assert delta == 0
        assert len(atom_types) == total_atoms
        assert n_pairs == round(
            total_atoms * pair_percentage / 100.0
        )

        sim_params_dict = {
            "temperature": temperature,
            "lattice_parameter": lattice_parameter,
            "system_size": system_size,
            "timestep": timestep,
            "ntimesteps": ntimesteps,
            "logstep": logstep,
            "tdamp": tdamp,
            "atom_type_to_reduce": atom_type_to_reduce,
            "reduction_percentage": reduction_percentage,
            "defect_percentage": 0.0,
            "atom_type_to_remove": 1,
            "vacancy_percentage": 0.0,
            "random_seed": random_seed,
            "atom_types": atom_types,
            "complementary_antisite_pairs": n_pairs,
            "complementary_antisite_pair_fraction":
                n_pairs / total_atoms,
            "complementary_antisite_atom_fraction":
                2 * n_pairs / total_atoms,
        }

        sbatch_options_dict = {
            "nproc": nproc,
        }

        print(
            f"Creating Ni50Ti50 simulation: "
            f"T = {temperature} K, "
            f"a = {lattice_parameter:.2f} Angstrom, "
            f"dt = {1000 * timestep:g} fs, "
            f"steps = {ntimesteps}, "
            f"complementary pairs = {pair_percentage:g}%, "
            f"Ni antisites = {n_pairs}, "
            f"Ti antisites = {n_pairs}, "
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

    assert len(simulation_ids) == len(
        antisite_pair_percentages
    )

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
    
