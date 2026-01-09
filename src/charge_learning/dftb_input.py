import os
from charge_learning.config import ANGULAR_MOMENTUM

def create_dftb_input(calc_dir: str, atom_types: list[str], sk_dir: str) -> str:
    input_file = os.path.join(calc_dir, "dftb_in.hsd")

    with open(input_file, 'w') as f:
        f.write('Geometry = GenFormat {\n')
        f.write('<<< "geometry.gen"\n')
        f.write('}\n\n')

        f.write('Driver = {}\n\n')

        f.write('Hamiltonian = DFTB {\n')
        f.write('  Scc = Yes\n')
        f.write('  SlaterKosterFiles {\n')

        for atom1 in atom_types:
            for atom2 in atom_types:
                sk_file = f"{atom1}-{atom2}.skf"
                sk_path = os.path.join(sk_dir, sk_file)
                if os.path.exists(sk_path):
                    f.write(f'    {atom1}-{atom2} = "{sk_path}"\n')

        f.write('  }\n')
        f.write('  MaxAngularMomentum {\n')

        for atom in atom_types:
            if atom in ANGULAR_MOMENTUM:
                f.write(f'    {atom} = "{ANGULAR_MOMENTUM[atom]}"\n')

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

    return input_file

def has_supported_atoms(atom_types: set[str], sk_dir: str) -> bool:
    supported_atoms = set()
    skf_files = os.listdir(sk_dir)
    for skf_file in skf_files:
        if skf_file.endswith('.skf'):
            atoms = skf_file.replace('.skf', '').split('-')
            supported_atoms.update(atoms)

    return atom_types.issubset(supported_atoms)
