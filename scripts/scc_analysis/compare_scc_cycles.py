#!/usr/bin/env python3
import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from multiprocessing import Pool

num_processes = 71

ML_DIR = "/home/achmaxim/Research/charge_learning/data/nio/calcs_chgml/calcs_trans3d_w_mio_minsp2"
VANILLA_DIR = "/home/achmaxim/Research/charge_learning/data/nio/nio_calcs_trans3d_w_mio/"
OUTPUT_HISTOGRAM = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_histogram_nio_minsp2.png"
OUTPUT_DATA = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_data_nio_minsp2.txt"

# ML_DIR = "/home/achmaxim/Research/charge_learning/data/cuzno/calcs_chgml/calcs_quasinano_minsp2_mae_lvl3"
# VANILLA_DIR = "/home/achmaxim/Research/charge_learning/data/cuzno/dftb_vdw_cuzno_quasinano/"
# OUTPUT_HISTOGRAM = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_histogram_cuzno_minsp2_mae_lvl3.png"
# OUTPUT_DATA = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_data_cuzno_minsp2_mae_lvl3.txt"

# ML_DIR = "/home/achmaxim/Research/charge_learning/data/llzo/calcs_chgml/calcs_llzo_PTBP"
# VANILLA_DIR = "/home/achmaxim/Research/charge_learning/data/llzo/llzo_calcs_PTBP/"
# OUTPUT_HISTOGRAM = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_histogram_llzo.png"
# OUTPUT_DATA = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_data_llzo.txt"

# ML_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/calcs_chgml/water"
# VANILLA_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/water_clusters/water/"
# OUTPUT_HISTOGRAM = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_histogram_water.png"
# OUTPUT_DATA = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_data_water.txt"

# ML_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/calcs_chgml/solvated_amino_acids"
# VANILLA_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/solvated_amino_acids/"
# OUTPUT_HISTOGRAM = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_histogram_solvated_amino_acids.png"
# OUTPUT_DATA = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_data_solvated_amino_acids.txt"

# ML_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/calcs_chgml/dipeptides"
# VANILLA_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/dipeptides/"
# OUTPUT_HISTOGRAM = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_histogram_dipeptides.png"
# OUTPUT_DATA = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_data_dipeptides.txt"

# ML_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/calcs_chgml/water_mbis"
# VANILLA_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/water_clusters/water/"
# OUTPUT_HISTOGRAM = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_histogram_water_mbis.png"
# OUTPUT_DATA = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_data_water_mbis.txt"

# ML_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/calcs_chgml/solvated_amino_acids_mbis"
# VANILLA_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/solvated_amino_acids/"
# OUTPUT_HISTOGRAM = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_histogram_solvated_amino_acids_mbis.png"
# OUTPUT_DATA = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_data_solvated_amino_acids_mbis.txt"

# ML_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/calcs_chgml/dipeptides_mbis"
# VANILLA_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/dipeptides/"
# OUTPUT_HISTOGRAM = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_histogram_dipeptides_mbis.png"
# OUTPUT_DATA = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_data_dipeptides_mbis.txt"

# ML_DIR = "/home/achmaxim/Research/charge_learning/data/llzo/calcs_chgml/calcs_llzo_PTBP_DFT"
# VANILLA_DIR = "/home/achmaxim/Research/charge_learning/data/llzo/llzo_calcs_PTBP/"
# OUTPUT_HISTOGRAM = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_histogram_llzo_DFT.png"
# OUTPUT_DATA = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_data_llzo_DFT.txt"

# ML_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/calcs_chgml/water_gasteiger"
# VANILLA_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/water_clusters/water/"
# OUTPUT_HISTOGRAM = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_histogram_water_gasteiger.png"
# OUTPUT_DATA = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_data_water_gasteiger.txt"

# ML_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/calcs_chgml/solvated_amino_acids_gasteiger"
# VANILLA_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/solvated_amino_acids/"
# OUTPUT_HISTOGRAM = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_histogram_solvated_amino_acids_gasteiger.png"
# OUTPUT_DATA = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_data_solvated_amino_acids_gasteiger.txt"

# ML_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/calcs_chgml/dipeptides_gasteiger"
# VANILLA_DIR = "/home/achmaxim/Research/charge_learning/data/spice/dftb_calcs/dipeptides/"
# OUTPUT_HISTOGRAM = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_histogram_dipeptides_gasteiger.png"
# OUTPUT_DATA = "/home/achmaxim/Research/charge_learning/scripts/scc_analysis/output/scc_comparison_data_dipeptides_gasteiger.txt"



def extract_scc_cycles_single(detailed_out_file):
    try:
        with open(detailed_out_file, 'r') as f:
            content = f.read()

        pattern = r'\s+(\d+)\s+-?\d+\.\d+E[+-]\d+\s+-?\d+\.\d+E[+-]\d+\s+\d+\.\d+E[+-]\d+'
        matches = re.findall(pattern, content)

        cycles = None
        if matches:
            cycles = int(matches[-1])

        converged = 'SCC converged' in content

        return cycles, converged, str(detailed_out_file)

    except Exception as e:
        return None, False, str(detailed_out_file)

def get_base_name(calc_dir_name):
    if calc_dir_name.startswith('calc_'):
        return calc_dir_name[5:]
    return calc_dir_name

def main():
    print("Comparing SCC cycles between ML and vanilla calculations...")

    ml_detailed_files = list(Path(ML_DIR).glob("**/detailed.out"))
    vanilla_detailed_files = list(Path(VANILLA_DIR).glob("**/detailed.out"))

    print(f"Found {len(ml_detailed_files)} ML detailed.out files")
    print(f"Found {len(vanilla_detailed_files)} vanilla detailed.out files")

    vanilla_map = {}
    for f in vanilla_detailed_files:
        base_name = str(f.parent.relative_to(Path(VANILLA_DIR)))
        vanilla_map[base_name] = f

    ml_files_to_process = []
    vanilla_files_to_process = []
    matched_names = []

    for ml_file in ml_detailed_files:
        parts = list(ml_file.parent.relative_to(Path(ML_DIR)).parts)
        if parts[0].startswith('calc_'):
            parts[0] = parts[0][5:]
        base_name = str(Path(*parts))

        if base_name in vanilla_map:
            ml_files_to_process.append(ml_file)
            vanilla_files_to_process.append(vanilla_map[base_name])
            matched_names.append(base_name)

    print(f"Found {len(matched_names)} matching calculations")
    print(f"Processing in parallel using {num_processes} cores...")

    with Pool(processes=num_processes) as pool:
        ml_results = pool.map(extract_scc_cycles_single, ml_files_to_process)
        vanilla_results = pool.map(extract_scc_cycles_single, vanilla_files_to_process)

    ml_cycles_list = []
    vanilla_cycles_list = []
    differences = []
    successful_names = []
    both_converged = 0
    ml_only_converged = 0
    vanilla_only_converged = 0
    neither_converged = 0
    failed_pairs = 0

    for i, name in enumerate(matched_names):
        ml_cycles, ml_converged, _ = ml_results[i]
        vanilla_cycles, vanilla_converged, _ = vanilla_results[i]

        if ml_cycles is not None and vanilla_cycles is not None:
            ml_cycles_list.append(ml_cycles)
            vanilla_cycles_list.append(vanilla_cycles)
            differences.append(ml_cycles - vanilla_cycles)
            successful_names.append(name)

            if ml_converged and vanilla_converged:
                both_converged += 1
            elif ml_converged:
                ml_only_converged += 1
            elif vanilla_converged:
                vanilla_only_converged += 1
            else:
                neither_converged += 1
        else:
            failed_pairs += 1

    print(f"""
Results:
Successfully compared: {len(ml_cycles_list)} pairs
Failed pairs: {failed_pairs}

Convergence comparison:
Both converged: {both_converged}
ML only converged: {ml_only_converged}
Vanilla only converged: {vanilla_only_converged}
Neither converged: {neither_converged}""")

    if ml_cycles_list:
        improvements = sum(1 for d in differences if d < 0)
        print(f"""
ML SCC Cycles Statistics:
Mean: {np.mean(ml_cycles_list):.2f}
Median: {np.median(ml_cycles_list):.2f}
Min: {np.min(ml_cycles_list)}
Max: {np.max(ml_cycles_list)}
Std: {np.std(ml_cycles_list):.2f}

Vanilla SCC Cycles Statistics:
Mean: {np.mean(vanilla_cycles_list):.2f}
Median: {np.median(vanilla_cycles_list):.2f}
Min: {np.min(vanilla_cycles_list)}
Max: {np.max(vanilla_cycles_list)}
Std: {np.std(vanilla_cycles_list):.2f}

Difference (ML - Vanilla) Statistics:
Mean: {np.mean(differences):.2f}
Median: {np.median(differences):.2f}
Min: {np.min(differences)}
Max: {np.max(differences)}
Std: {np.std(differences):.2f}""")

        ml_better = sum(1 for d in differences if d < 0)
        equal = sum(1 for d in differences if d == 0)
        vanilla_better = sum(1 for d in differences if d > 0)

        print(f"""
Performance Comparison:
ML used fewer cycles: {ml_better}/{len(differences)} cases ({100*ml_better/len(differences):.1f}%)
Equal SCC cycles: {equal}/{len(differences)} cases ({100*equal/len(differences):.1f}%)
Vanilla used fewer cycles: {vanilla_better}/{len(differences)} cases ({100*vanilla_better/len(differences):.1f}%)""")

        fig, axes = plt.subplots(1, 3, figsize=(20, 6))

        categories = ['ML Better\n(fewer cycles)', 'Equal\nSCC Cycles', 'Vanilla Better\n(fewer cycles)']
        counts = [ml_better, equal, vanilla_better]
        colors = ['#2ecc71', '#95a5a6', '#e74c3c']

        bars = axes[0].bar(categories, counts, color=colors, edgecolor='black', linewidth=1.5)

        axes[0].set_ylabel('Number of Calculations', fontsize=12)
        axes[0].set_title(f'ML vs Vanilla SCC Cycles Comparison (n={len(differences)})', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='y')

        for i, (bar, count) in enumerate(zip(bars, counts)):
            height = bar.get_height()
            percentage = 100 * count / len(differences)
            axes[0].text(bar.get_x() + bar.get_width()/2., height,
                   f'{count}\n({percentage:.1f}%)',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')

        axes[0].set_ylim(0, max(counts) * 1.10)

        axes[1].hist(differences, bins=40, alpha=0.7, color='#3498db', edgecolor='black')
        axes[1].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero difference')
        axes[1].set_title('Difference Distribution (Linear Scale)', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Difference in SCC Cycles (negative = ML better)', fontsize=12)
        axes[1].set_ylabel('Frequency', fontsize=12)
        axes[1].locator_params(axis='x', nbins=15)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        stats_text = f'Mean: {np.mean(differences):.1f}\nMedian: {np.median(differences):.1f}\nStd: {np.std(differences):.1f}'
        axes[1].text(0.05, 0.95, stats_text, transform=axes[1].transAxes,
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        axes[2].hist(differences, bins=40, alpha=0.7, color='#3498db', edgecolor='black')
        axes[2].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero difference')
        axes[2].set_title('Difference Distribution (Log Scale)', fontsize=14, fontweight='bold')
        axes[2].set_xlabel('Difference in SCC Cycles (negative = ML better)', fontsize=12)
        axes[2].set_ylabel('Frequency (log scale)', fontsize=12)
        axes[2].set_yscale('log')
        axes[2].locator_params(axis='x', nbins=15)
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(OUTPUT_HISTOGRAM, dpi=300, bbox_inches='tight')
        print(f"\nHistogram saved to: {OUTPUT_HISTOGRAM}")

        with open(OUTPUT_DATA, 'w') as f:
            output = f"""SCC Cycles Comparison: ML vs Vanilla
====================================

ML Directory: {ML_DIR}
Vanilla Directory: {VANILLA_DIR}

Total matched pairs: {len(ml_cycles_list)}
Failed pairs: {failed_pairs}

Convergence:
Both converged: {both_converged}
ML only converged: {ml_only_converged}
Vanilla only converged: {vanilla_only_converged}
Neither converged: {neither_converged}

ML Statistics:
Mean: {np.mean(ml_cycles_list):.2f}
Median: {np.median(ml_cycles_list):.2f}
Min: {np.min(ml_cycles_list)}
Max: {np.max(ml_cycles_list)}
Std: {np.std(ml_cycles_list):.2f}

Vanilla Statistics:
Mean: {np.mean(vanilla_cycles_list):.2f}
Median: {np.median(vanilla_cycles_list):.2f}
Min: {np.min(vanilla_cycles_list)}
Max: {np.max(vanilla_cycles_list)}
Std: {np.std(vanilla_cycles_list):.2f}

Difference (ML - Vanilla) Statistics:
Mean: {np.mean(differences):.2f}
Median: {np.median(differences):.2f}
Min: {np.min(differences)}
Max: {np.max(differences)}
Std: {np.std(differences):.2f}

Performance Comparison:
ML used fewer cycles: {ml_better}/{len(differences)} cases ({100*ml_better/len(differences):.1f}%)
Equal SCC cycles: {equal}/{len(differences)} cases ({100*equal/len(differences):.1f}%)
Vanilla used fewer cycles: {vanilla_better}/{len(differences)} cases ({100*vanilla_better/len(differences):.1f}%)

"""
            max_name_len = max(max(len(name) for name in successful_names), len("Name"))
            col1_width = max_name_len
            col2_width = 15
            col3_width = 15
            col4_width = 15
            sep = "     "
            table_width = col1_width + len(sep) + col2_width + len(sep) + col3_width + len(sep) + col4_width

            output += "Per-calculation comparison:\n"
            output += "=" * table_width + "\n"
            output += f"{'Name':<{col1_width}}{sep}{'ML_Cycles':<{col2_width}}{sep}{'Vanilla_Cycles':<{col3_width}}{sep}{'Difference':<{col4_width}}\n"
            output += "-" * table_width + "\n"
            for i, name in enumerate(successful_names):
                output += f"{name:<{col1_width}}{sep}{str(ml_cycles_list[i]):<{col2_width}}{sep}{str(vanilla_cycles_list[i]):<{col3_width}}{sep}{str(differences[i]):<{col4_width}}\n"
            output += "=" * table_width + "\n"

            f.write(output)

        print(f"Data saved to: {OUTPUT_DATA}")
        # plt.show()

    else:
        print("No matching data found!")

if __name__ == "__main__":
    main()
