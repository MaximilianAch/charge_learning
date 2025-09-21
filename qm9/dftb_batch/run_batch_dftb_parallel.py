#!/usr/bin/env python3
import os
import subprocess
import shutil
from pathlib import Path
from multiprocessing import Pool, Lock
import time

# Directories
xyz_dir = "/home/achmaxim/Research/density_learning/aims/mols/calcs/qm9/qm9_xyz"
output_dir = "/home/achmaxim/Research/charge_learning/qm9"
sk_dir = "/home/achmaxim/Research/charge_learning/qm9/3ob/skfiles"
num_processes=36

# DFTB+ executable
dftb_exe = "dftb+"


def convert_xyz_to_gen(xyz_file, gen_file):
    """Convert XYZ format to DFTB+ GEN format and return atom types"""
    with open(xyz_file, 'r') as f:
        lines = f.readlines()

    n_atoms = int(lines[0].strip())
    energy_line = lines[1].strip()  # Contains energy

    # Extract atom types and coordinates
    atoms = []
    atom_types = set()

    for i in range(2, 2 + n_atoms):
        parts = lines[i].strip().split()
        atom_type = parts[0]
        coords = [float(x) for x in parts[1:4]]
        atoms.append((atom_type, coords))
        atom_types.add(atom_type)

    # Create GEN format
    atom_types = sorted(list(atom_types))
    type_map = {t: i+1 for i, t in enumerate(atom_types)}

    with open(gen_file, 'w') as f:
        f.write(f"{n_atoms} C\n")
        f.write(" ".join(atom_types) + "\n")

        for i, (atom_type, coords) in enumerate(atoms):
            type_id = type_map[atom_type]
            f.write(f"{i+1:5d} {type_id:2d} {coords[0]:15.10f} {coords[1]:15.10f} {coords[2]:15.10f}\n")

    return atom_types

def create_dftb_input(calc_dir, atom_types):
    """Create DFTB+ input file for specific atom types"""
    input_file = os.path.join(calc_dir, "dftb_in.hsd")

    # Angular momentum for each element (3ob parameter set)
    angular_momentum = {
        'H': 's',
        'C': 'p',
        'N': 'p',
        'O': 'p',
        'P': 'd',
        'S': 'd',
        'F': 'p',
        'Cl': 'd',
        'Br': 'd',
        'I': 'd',
        'Ca': 'd',
        'K': 'd',
        'Mg': 'd',
        'Na': 'd',
        'Zn': 'd'
    }

    with open(input_file, 'w') as f:
        f.write('Geometry = GenFormat {\n')
        f.write('<<< "geometry.gen"\n')
        f.write('}\n\n')

        f.write('Driver = {}\n\n')

        f.write('Hamiltonian = DFTB {\n')
        f.write('  Scc = Yes\n')
        f.write('  SlaterKosterFiles {\n')

        # Only include SK files for atom pairs present in molecule
        for atom1 in atom_types:
            for atom2 in atom_types:
                sk_file = f"{atom1}-{atom2}.skf"
                sk_path = os.path.join(sk_dir, sk_file)
                if os.path.exists(sk_path):
                    f.write(f'    {atom1}-{atom2} = "{sk_path}"\n')

        f.write('  }\n')
        f.write('  MaxAngularMomentum {\n')

        # Only include angular momentum for atoms present
        for atom in atom_types:
            if atom in angular_momentum:
                f.write(f'    {atom} = "{angular_momentum[atom]}"\n')

        f.write('  }\n')
        f.write('}\n\n')

        f.write('Analysis {\n')
        f.write('  PrintForces = Yes\n')
        f.write('}\n\n')

        f.write('Options {\n')
        f.write('  WriteResultsTag = Yes\n')
        f.write('  WriteChargesAsText = Yes\n')
        f.write('}\n\n')

        f.write('ParserOptions {\n')
        f.write('  ParserVersion = 14\n')
        f.write('}\n')

def run_single_calculation(mol_id):
    """Run DFTB+ calculation for a single structure - for multiprocessing"""
    xyz_file = os.path.join(xyz_dir, f"{mol_id}.xyz")
    calc_dir = os.path.join(output_dir, f"calcs/calc_{mol_id}")

    try:
        # Create calculation directory
        os.makedirs(calc_dir, exist_ok=True)

        # Convert XYZ to GEN format and get atom types
        gen_file = os.path.join(calc_dir, "geometry.gen")
        atom_types = convert_xyz_to_gen(xyz_file, gen_file)

        # Create input file for this specific molecule
        create_dftb_input(calc_dir, atom_types)

        # Run DFTB+ calculation
        result = subprocess.run([dftb_exe], cwd=calc_dir,
                              capture_output=True, text=True, timeout=300)

        if result.returncode == 0:
            return f"SUCCESS: {mol_id}"
        else:
            # Save error log
            with open(os.path.join(calc_dir, "error.log"), 'w') as f:
                f.write(result.stderr)
            return f"FAILED: {mol_id}"

    except subprocess.TimeoutExpired:
        return f"TIMEOUT: {mol_id}"
    except Exception as e:
        return f"ERROR: {mol_id} - {str(e)}"


def get_atom_types_from_xyz(xyz_file):
    """Extract atom types from XYZ file"""
    with open(xyz_file, 'r') as f:
        lines = f.readlines()

    n_atoms = int(lines[0].strip())
    atom_types = set()

    for i in range(2, 2 + n_atoms):
        parts = lines[i].strip().split()
        atom_type = parts[0]
        atom_types.add(atom_type)

    return atom_types

def has_supported_atoms(atom_types):
    """Check if all atom types have available Slater-Koster files"""
    # Check what atoms are available in the 3ob parameter set
    supported_atoms = set()
    try:
        skf_files = os.listdir(sk_dir)
        for skf_file in skf_files:
            if skf_file.endswith('.skf'):
                atoms = skf_file.replace('.skf', '').split('-')
                supported_atoms.update(atoms)
    except:
        # Fallback to common 3ob atoms
        supported_atoms = {'C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'Ca', 'K', 'Mg', 'Na', 'Zn'}

    return atom_types.issubset(supported_atoms)

def is_calculation_converged(detailed_out_file):
    """Check if calculation converged by looking for 'SCC converged' in detailed.out"""
    if not os.path.exists(detailed_out_file):
        return False

    try:
        with open(detailed_out_file, 'r') as f:
            content = f.read()
            return 'SCC converged' in content
    except:
        return False

def main():
    # Get list of molecules that need to be calculated
    mol_ids = []
    skipped_unsupported = 0

    for mol_id in range(1, 133886):  # QM9 molecules 1-133885
        xyz_file = os.path.join(xyz_dir, f"{mol_id}.xyz")
        calc_dir = os.path.join(output_dir, f"calcs/calc_{mol_id}")
        detailed_out = os.path.join(calc_dir, "detailed.out")

        # Skip if xyz doesn't exist
        if not os.path.exists(xyz_file):
            continue

        # Skip if already calculated AND converged
        if os.path.exists(detailed_out) and is_calculation_converged(detailed_out):
            continue

        # Check if molecule has only supported atoms
        atom_types = get_atom_types_from_xyz(xyz_file)
        if not has_supported_atoms(atom_types):
            skipped_unsupported += 1
            continue

        mol_ids.append(mol_id)

    total_mols = len(mol_ids)
    print(f"Found {total_mols} QM9 molecules that need to be calculated using {num_processes} cores")
    print(f"Skipped {skipped_unsupported} molecules with unsupported atoms (F, Cl, Br, etc.)")

    start_time = time.time()

    # Run calculations in parallel using num_processes processes
    with Pool(processes=num_processes) as pool:
        results = pool.map(run_single_calculation, mol_ids)

    # Count and categorize results
    successful_results = [r for r in results if r.startswith("SUCCESS")]
    failed_results = [r for r in results if not r.startswith("SUCCESS") and not r.startswith("SKIP")]
    skipped_results = [r for r in results if r.startswith("SKIP")]

    successful = len(successful_results)
    failed = len(failed_results)
    skipped = len(skipped_results)

    # Print final results
    elapsed = time.time() - start_time
    print(f"\nCompleted in {elapsed/3600:.2f} hours")
    print(f"Final results: {successful} successful, {failed} failed, {skipped} skipped out of {total_mols} total")
    print(f"Average rate: {total_mols/elapsed:.1f} calculations per second")

    # Print failed calculations if any
    if failed_results:
        print(f"\nFailed calculations ({len(failed_results)}):")
        for result in failed_results:
            print(f"  {result}")

    # Print skipped calculations if any (first 20 only to avoid spam)
    if skipped_results:
        print(f"\nSkipped calculations ({len(skipped_results)}):")
        for result in skipped_results[:20]:
            print(f"  {result}")
        if len(skipped_results) > 20:
            print(f"  ... and {len(skipped_results) - 20} more")

    # Save summary
    with open(os.path.join(output_dir, "batch_summary.txt"), 'w') as f:
        f.write(f"DFTB+ Batch Calculation Summary\n")
        f.write(f"Total molecules: {total_mols}\n")
        f.write(f"Successful: {successful}\n")
        f.write(f"Failed: {failed}\n")
        f.write(f"Skipped: {skipped}\n")
        f.write(f"Runtime: {elapsed/3600:.2f} hours\n")
        f.write(f"Average rate: {total_mols/elapsed:.1f} calc/s\n")

        if failed_results:
            f.write(f"\nFailed calculations ({len(failed_results)}):\n")
            for result in failed_results:
                f.write(f"  {result}\n")

        if skipped_results:
            f.write(f"\nSkipped calculations ({len(skipped_results)}):\n")
            for result in skipped_results:
                f.write(f"  {result}\n")

if __name__ == "__main__":
    main()