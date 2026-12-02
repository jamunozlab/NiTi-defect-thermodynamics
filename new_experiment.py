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

    import numpy as np

    # Complementary antisite-pair introduction sweep
    # starting from Ni51Ti49.
    #
    # Preserve all 160 preexisting Ni_Ti antisites.
    # Introduce 0, 1, 2, 3, 4, 5 additional antisite pairs.
    # Maintain constant overall composition.

    system_size = 20
    temperature = 300
    lattice_parameter = 3.00
    random_seed = 12347

    total_atoms = 2 * system_size**3
    n_Ni_sites = system_size**3
    n_Ti_sites = system_size**3

    initial_Ni_fraction = 0.51
    max_pairs = 5

    initial_n_Ni_Ti = int(
        round((initial_Ni_fraction - 0.50) * total_atoms)
    )

    # Generate the ordered B2 structure.
    # Type 1 = Ni, type 2 = Ti.

    reference_atom_types = np.tile(
        [1, 2], system_size**3
    )

    # Sublattice indices (zero-based).

    Ni_sites = np.arange(0, total_atoms, 2)
    Ti_sites = np.arange(1, total_atoms, 2)

    rng = np.random.RandomState(random_seed)

    # Reproduce the original Ni51Ti49 reference configuration.

    initial_Ni_Ti_indices = rng.choice(
        Ti_sites,
        size=initial_n_Ni_Ti,
        replace=False,
    )

    reference_atom_types[initial_Ni_Ti_indices] = 1

    # Reproduce the minority Ti_Ni antisite positions
    # used in experiments 000056-000058.
    #
    # Select eight positions, as in the previous experiment,
    # even though only the first five will be used here.

    new_Ti_Ni_indices = rng.choice(
        Ni_sites,
        size=8,
        replace=False,
    )

    # Identify correctly occupied Ti sublattice sites.
    # Exclude all preexisting Ni_Ti antisites.

    Ti_Ti_indices = Ti_sites[
        reference_atom_types[Ti_sites] == 2
    ]

    # Select additional Ni_Ti antisite positions.

    new_Ni_Ti_indices = rng.choice(
        Ti_Ti_indices,
        size=max_pairs,
        replace=False,
    )

    experiment_description = (
        "NiTi LAMMPS antisite-pair introduction sweep\n"
        "Reference composition: Ni51Ti49\n"
        f"Temperature: {temperature} K\n"
        f"Lattice parameter: {lattice_parameter:.2f} Angstrom\n"
        f"System size: {system_size} x {system_size} x {system_size}\n"
        "Defect species: complementary antisite pairs\n"
        f"Preexisting Ni_Ti antisites: {initial_n_Ni_Ti}\n"
        f"Introduced antisite pairs: 0 through {max_pairs} inclusive\n"
        "Constant composition: Ni51Ti49\n"
        "Preserved preexisting antisite positions\n"
        "Reused minority Ti_Ni antisite positions\n"
        "Randomly distributed complementary antisites\n"
        "Explicit atom_types arrays\n"
        "Nested antisite-pair configurations\n"
        "No vacancies\n"
        f"Random seed: {random_seed}\n"
        "MPI processes per simulation: 4\n"
    )

    previous_atom_types = reference_atom_types.copy()

    for n_pairs in range(max_pairs + 1):

        atom_types = reference_atom_types.copy()

        # Introduce complementary antisites.

        atom_types[new_Ti_Ni_indices[:n_pairs]] = 2
        atom_types[new_Ni_Ti_indices[:n_pairs]] = 1

        # Verify the configuration.

        n_Ni_Ti = np.count_nonzero(
            atom_types[Ti_sites] == 1
        )

        n_Ti_Ni = np.count_nonzero(
            atom_types[Ni_sites] == 2
        )

        n_Ni = np.count_nonzero(atom_types == 1)
        n_Ti = np.count_nonzero(atom_types == 2)

        # Verify antisite populations.

        assert n_Ti_Ni == n_pairs
        assert n_Ni_Ti == initial_n_Ni_Ti + n_pairs

        # Verify constant composition.

        assert n_Ni == n_Ni_sites + initial_n_Ni_Ti
        assert n_Ti == n_Ti_sites - initial_n_Ni_Ti
        assert n_Ni + n_Ti == total_atoms

        # Verify preservation of all original antisites.

        assert np.all(
            atom_types[initial_Ni_Ti_indices] == 1
        )

        # Verify the number of modified atomic identities
        # relative to the reference configuration.

        assert np.count_nonzero(
            atom_types != reference_atom_types
        ) == 2 * n_pairs

        # Verify nested configurations.

        if n_pairs > 0:

            assert np.count_nonzero(
                atom_types != previous_atom_types
            ) == 2

        previous_atom_types = atom_types.copy()

        sim_params_dict = {
            "temperature": temperature,
            "lattice_parameter": lattice_parameter,
            "system_size": system_size,
            "atom_types": atom_types.tolist(),
            "atom_type_to_reduce": 2,
            "reduction_percentage": 0.0,
            "defect_percentage": 0.0,
            "atom_type_to_remove": 2,
            "vacancy_percentage": 0.0,
            "random_seed": random_seed,
        }

        sbatch_options_dict = {
            "nproc": 4,
        }

        print(
            f"Creating simulation with {n_pairs} new antisite pairs "
            f"(Ni_Ti: {n_Ni_Ti}, "
            f"Ti_Ni: {n_Ti_Ni}, "
            f"Total antisites: {n_Ni_Ti + n_Ti_Ni}, "
            f"Ni atoms: {n_Ni}, "
            f"Ti atoms: {n_Ti}, "
            f"Ni concentration: "
            f"{100.0 * n_Ni / total_atoms:.6f}%)"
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
    
