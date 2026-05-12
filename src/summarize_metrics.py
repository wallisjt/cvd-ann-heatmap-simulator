"""
summarize_metrics.py

Summarizes the CVD validation metrics.

This script:
1. Reads data/output/metrics/cvd_metrics.csv
2. Groups results by CVD mode
3. Computes average metrics for each mode
4. Saves a cleaner summary CSV
5. Prints a report-friendly table to the terminal
"""

import csv
from pathlib import Path


# ============================================================
# CSV helpers
# ============================================================

def read_metrics_csv(csv_path):
    """
    Read the raw metrics CSV and return rows as dictionaries.
    Numeric fields are converted from strings to floats where possible.
    """
    rows = []

    with open(csv_path, mode="r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            clean_row = {}

            for key, value in row.items():
                if key in ["image", "mode"]:
                    clean_row[key] = value
                else:
                    clean_row[key] = float(value)

            rows.append(clean_row)

    return rows


def write_summary_csv(summary_rows, output_path):
    """
    Write summary rows to a CSV file.
    """
    if not summary_rows:
        print("No summary rows to write.")
        return

    fieldnames = list(summary_rows[0].keys())

    with open(output_path, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for row in summary_rows:
            writer.writerow(row)


# ============================================================
# Summary logic
# ============================================================

def group_rows_by_mode(rows):
    """
    Group raw metric rows by CVD mode.
    """
    grouped = {}

    for row in rows:
        mode = row["mode"]

        if mode not in grouped:
            grouped[mode] = []

        grouped[mode].append(row)

    return grouped


def average_metric(rows, metric_name):
    """
    Compute average value for a metric across several rows.
    """
    values = [row[metric_name] for row in rows]
    return sum(values) / len(values)


def summarize_by_mode(rows):
    """
    Compute average metrics for each CVD mode.
    """
    grouped = group_rows_by_mode(rows)

    summary_rows = []

    for mode, mode_rows in grouped.items():
        summary = {
            "mode": mode,
            "num_images": len(mode_rows),
            "avg_severity": average_metric(mode_rows, "severity"),
            "avg_rgb_abs_diff": average_metric(mode_rows, "mean_rgb_abs_diff"),
            "avg_lab_delta_e": average_metric(mode_rows, "mean_lab_delta_e"),
            "avg_luminance_abs_diff": average_metric(mode_rows, "mean_luminance_abs_diff"),
            "avg_rg_contrast_reduction_percent": average_metric(
                mode_rows,
                "rg_contrast_reduction_percent"
            ),
            "avg_by_contrast_reduction_percent": average_metric(
                mode_rows,
                "by_contrast_reduction_percent"
            ),
        }

        summary_rows.append(summary)

    mode_order = {"protan": 0, "deutan": 1, "tritan": 2}
    summary_rows.sort(key=lambda row: mode_order.get(row["mode"], 99))

    return summary_rows


# ============================================================
# Printing
# ============================================================

def print_summary_table(summary_rows):
    """
    Print a clean terminal summary table.
    """
    print()
    print("Average Validation Metrics by CVD Mode")
    print("-" * 105)

    header = (
        f"{'Mode':10s} "
        f"{'Images':>6s} "
        f"{'Severity':>9s} "
        f"{'RGB Diff':>10s} "
        f"{'Delta E':>10s} "
        f"{'Lum Diff':>10s} "
        f"{'RG Red.%':>10s} "
        f"{'BY Red.%':>10s}"
    )

    print(header)
    print("-" * 105)

    for row in summary_rows:
        print(
            f"{row['mode']:10s} "
            f"{int(row['num_images']):6d} "
            f"{row['avg_severity']:9.2f} "
            f"{row['avg_rgb_abs_diff']:10.3f} "
            f"{row['avg_lab_delta_e']:10.3f} "
            f"{row['avg_luminance_abs_diff']:10.5f} "
            f"{row['avg_rg_contrast_reduction_percent']:10.2f} "
            f"{row['avg_by_contrast_reduction_percent']:10.2f}"
        )

    print("-" * 105)
    print()


def print_interpretation(summary_rows):
    """
    Print a short interpretation guide for the metrics.
    """
    print("Interpretation:")
    print("- Protan and deutan should show strong red-green contrast reduction.")
    print("- Tritan should show stronger blue-yellow contrast reduction.")
    print("- Luminance difference should stay relatively low so scene structure is preserved.")
    print("- Negative reduction means that opponent channel increased instead of decreased.")
    print()


# ============================================================
# Main
# ============================================================

def main():
    project_root = Path(__file__).resolve().parents[1]

    metrics_folder = project_root / "data" / "output" / "metrics"
    input_csv = metrics_folder / "cvd_metrics.csv"
    output_csv = metrics_folder / "cvd_metrics_summary.csv"

    if not input_csv.exists():
        print(f"Could not find metrics file: {input_csv}")
        print("Run this first:")
        print("python .\\src\\run_metrics.py")
        return

    rows = read_metrics_csv(input_csv)

    if not rows:
        print("Metrics CSV is empty.")
        return

    summary_rows = summarize_by_mode(rows)

    write_summary_csv(summary_rows, output_csv)

    print_summary_table(summary_rows)
    print_interpretation(summary_rows)

    print(f"Saved summary CSV: {output_csv}")


if __name__ == "__main__":
    main()