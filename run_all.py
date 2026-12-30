"""
Run the whole pipeline in the correct order, from the repository root:

    python run_all.py           # full run (the numbers for the paper)
    python run_all.py --smoke   # a few minutes, only checks that everything runs

Outputs of earlier runs are moved to old_outputs/<time>/ first, so stale rows or files
cannot be mixed with new results.
"""

import os
import shutil
import subprocess
import sys
import time

OUTPUTS = [
    "graph_properties_dataset.csv",
    "unified_graphs.pt",
    "runtime_benchmark.csv",
    "dataset_summary.csv",
    "timing_by_n.csv",
    "best_gnn_model.pt",
    "wl_hashes.npy",
    "revision_results",
    "Evaluation_Results_Summary.xlsx",
    "Revision_Results_Summary.xlsx",
]

STEPS = [
    "primary_benchmark/dataset_generation.py",
    "primary_benchmark/tabular_ml.py",
    "primary_benchmark/gnn_model.py",
    "diagnostic_suite/exp1_feature_and_leakage_analysis.py",
    "diagnostic_suite/exp2_tabular_extended.py",
    "diagnostic_suite/exp3_gnn_comprehensive.py",
    "diagnostic_suite/timing_benchmark.py",
    "primary_benchmark/visualizations_and_analysis.py",
]


def main():
    env = dict(os.environ)
    if "--smoke" in sys.argv:
        env.update(GRAPH_SAMPLES="1500", GNN_EPOCHS="2")
        print("SMOKE TEST: the resulting numbers are meaningless.")

    backup = os.path.join("old_outputs", time.strftime("%Y%m%d-%H%M%S"))
    for name in OUTPUTS:
        if os.path.exists(name):
            os.makedirs(backup, exist_ok=True)
            shutil.move(name, os.path.join(backup, name))

    for step in STEPS:
        print(f"\n########## {step} ##########", flush=True)
        subprocess.run([sys.executable, step], check=True, env=env)


if __name__ == "__main__":
    main()
