#!/usr/bin/env python3
import numpy as np
from pathlib import Path

def test_single_calculation(calc_dir):
    """Test charge extraction for a single calculation"""
    calc_dir = Path(calc_dir)
    mol_id = int(calc_dir.name.replace('calc_', ''))

    # Read geometry file for coordinates and elements
    gen_file = calc_dir / "geometry.gen"
    charges_file = calc_dir / "charges.dat"

    print(f"Testing molecule {mol_id}")
    print(f"Gen file: {gen_file.exists()}")
    print(f"Charges file: {charges_file.exists()}")

    if not gen_file.exists() or not charges_file.exists():
        return None

    # Parse geometry file
    with open(gen_file, 'r') as f:
        lines = f.readlines()

    n_atoms = int(lines[0].split()[0])
    atom_types_line = lines[1].strip().split()
    type_to_element = {i+1: element for i, element in enumerate(atom_types_line)}

    elements = []
    coordinates = []

    for i in range(2, 2 + n_atoms):
        parts = lines[i].split()
        atom_idx = int(parts[0])
        type_idx = int(parts[1])
        x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
        elements.append(type_to_element[type_idx])
        coordinates.append([x, y, z])

    print(f"Elements: {elements}")
    print(f"N atoms: {n_atoms}")

    # Parse charges file - DFTB+ format
    with open(charges_file, 'r') as f:
        lines = f.readlines()

    print(f"Charges file content:")
    for i, line in enumerate(lines[:10]):  # Show first 10 lines
        print(f"  Line {i}: {line.strip()}")

    charges = []
    try:
        # DFTB+ charges.dat format varies:
        # Line 0: number of atoms
        # Line 1: header
        # Lines 2+: charge data (format varies between molecules)

        # Extract all valid charges from data lines
        for i, line in enumerate(lines[2:], start=2):  # Skip header lines
            line = line.strip()
            if line and not line.startswith('0 0') and line != '0':
                try:
                    # Try to parse first number as charge
                    charge = float(line.split()[0])
                    # Skip lines that are essentially zero (derivatives)
                    if abs(charge) > 1e-10:
                        charges.append(charge)
                        print(f"  Extracted charge {len(charges)}: {charge} from line {i}")
                        if len(charges) == n_atoms:
                            break
                except (ValueError, IndexError):
                    continue

    except Exception as e:
        print(f"Error: {e}")
        return None

    print(f"Final charges: {charges}")
    print(f"Total charge: {sum(charges):.6f}")

    return charges

import sys

# Test specified molecule or default to 184
calc_dir = sys.argv[1] if len(sys.argv) > 1 else "/home/achmaxim/Research/charge_learning/qm9/calcs/calc_184"
test_single_calculation(calc_dir)