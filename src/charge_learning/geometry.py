def read_xyz(xyz_file: str) -> tuple[list[str], list[list[float]], int]:
    with open(xyz_file, 'r') as f:
        lines = f.readlines()

    n_atoms = int(lines[0].strip())

    atoms = []
    atom_types = []

    for i in range(2, 2 + n_atoms):
        parts = lines[i].strip().split()
        atom_type = parts[0]
        coords = [float(x) for x in parts[1:4]]
        atoms.append((atom_type, coords))
        atom_types.append(atom_type)

    elements = [a[0] for a in atoms]
    coordinates = [a[1] for a in atoms]

    return elements, coordinates, n_atoms

def write_gen(gen_file: str, elements: list[str], coordinates: list[list[float]]) -> list[str]:
    atom_types = sorted(list(set(elements)))
    type_map = {t: i+1 for i, t in enumerate(atom_types)}
    n_atoms = len(elements)

    with open(gen_file, 'w') as f:
        f.write(f"{n_atoms} C\n")
        f.write(" ".join(atom_types) + "\n")

        for i, (element, coords) in enumerate(zip(elements, coordinates)):
            type_id = type_map[element]
            f.write(f"{i+1:5d} {type_id:2d} {coords[0]:15.10f} {coords[1]:15.10f} {coords[2]:15.10f}\n")

    return atom_types

def convert_xyz_to_gen(xyz_file: str, gen_file: str) -> list[str]:
    elements, coordinates, n_atoms = read_xyz(xyz_file)
    atom_types = write_gen(gen_file, elements, coordinates)
    return atom_types

def get_atom_types_from_xyz(xyz_file: str) -> set[str]:
    with open(xyz_file, 'r') as f:
        lines = f.readlines()

    n_atoms = int(lines[0].strip())
    atom_types = set()

    for i in range(2, 2 + n_atoms):
        parts = lines[i].strip().split()
        atom_type = parts[0]
        atom_types.add(atom_type)

    return atom_types
