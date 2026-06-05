#!/usr/bin/env python3
import os
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))

from charge_learning.geometry import convert_xyz_to_gen, get_atom_types_from_xyz
from charge_learning.dftb_input import create_dftb_input, has_supported_atoms
from charge_learning.convergence import is_converged
from charge_learning.dftb_runner import run_parallel_calculations, find_calculation_directories, write_summary
from charge_learning.config import get_sk_dir

prepare_input_files = False

output_dir = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/dipeptides_e5_mio/" # enter path
num_processes = 72
dftb_exe = "dftb+"

if prepare_input_files:
    param = "3ob"
    xyz_dir = "/home/achmaxim/Research/density_learning/aims/mols/calcs/qm9/qm9_xyz"
    sk_dir = get_sk_dir(param)

def main():
    calc_dirs = []
    skipped_unsupported = 0

    if prepare_input_files:
        for mol_id in range(1, 133886):
            calc_dir = os.path.join(output_dir, f"calcs_{param}/calc_{mol_id}")
            detailed_out = os.path.join(calc_dir, "detailed.out")

            xyz_file = os.path.join(xyz_dir, f"{mol_id}.xyz")
            if not os.path.exists(xyz_file):
                continue

            atom_types = get_atom_types_from_xyz(xyz_file)
            if not has_supported_atoms(atom_types, sk_dir):
                skipped_unsupported += 1
                continue

            if os.path.exists(detailed_out) and is_converged(detailed_out):
                continue

            os.makedirs(calc_dir, exist_ok=True)
            gen_file = os.path.join(calc_dir, "geometry.gen")
            atom_types_list = convert_xyz_to_gen(xyz_file, gen_file)
            create_dftb_input(calc_dir, atom_types_list, sk_dir)

            calc_dirs.append(calc_dir)
    else:
        all_calc_dirs = find_calculation_directories(output_dir)
        for calc_dir in all_calc_dirs:
            detailed_out = os.path.join(calc_dir, "detailed.out")
            if os.path.exists(detailed_out) and is_converged(detailed_out):
                continue
            calc_dirs.append(calc_dir)

    if skipped_unsupported > 0:
        print(f"Skipped {skipped_unsupported} molecules with unsupported atoms")

    results = run_parallel_calculations(calc_dirs, num_processes, dftb_exe)

    summary_file = os.path.join(output_dir, "calculation_summary.txt")
    write_summary(results, summary_file)

if __name__ == "__main__":
    main()
