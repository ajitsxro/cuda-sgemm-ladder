# Turns results/results.csv into two charts (percent of cuBLAS, GFLOPS vs size)
# and a markdown results table for the README.

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV_PATH = "results/results.csv"
OUT_DIR = "results"

KERNEL_COLORS = {
    "0_cuBLAS": "#666666",
    "1_naive": "#257de0",
    "2_coalesced": "#f47230",
    "3_shared_mem": "#00b894",
    "4_1d_blocktile": "#f2a600",
    "5_2d_blocktile": "#6a4ce2",
}


def load_rows(path):
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["size"] = int(row["size"])
            row["time_ms"] = float(row["time_ms"])
            row["gflops"] = float(row["gflops"])
            row["pct_of_cublas"] = float(row["pct_of_cublas"])
            row["max_abs_error"] = float(row["max_abs_error"])
            row["passed"] = row["passed"] == "1"
            rows.append(row)
    return rows


def remove_spines(ax, sides):
    for side in sides:
        ax.spines[side].set_visible(False)


def plot_pct_of_cublas(rows, size):
    names = []
    pcts = []
    colors = []
    for row in rows:
        if row["size"] == size:
            names.append(row["kernel"])
            pcts.append(row["pct_of_cublas"])
            colors.append(KERNEL_COLORS.get(row["kernel"], "#257de0"))

    fig, ax = plt.subplots(figsize=(8, 4))
    y_positions = list(range(len(names)))
    ax.barh(y_positions, pcts, color=colors, height=0.6)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(names)
    ax.invert_yaxis()

    for i in range(len(pcts)):
        ax.text(pcts[i] + 1, y_positions[i], f"{pcts[i]:.1f}%",
                va="center", fontsize=9, color="#191919")

    ax.set_xlim(0, 115)
    ax.set_xlabel("% of cuBLAS throughput")
    ax.set_title(f"SGEMM performance, M = N = K = {size}", loc="left")
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    remove_spines(ax, ["top", "right", "left"])
    fig.tight_layout()

    out_path = os.path.join(OUT_DIR, "pct_of_cublas.png")
    fig.savefig(out_path, dpi=150)
    print("Wrote", out_path)


def plot_gflops_vs_size(rows):
    kernel_order = []
    points = {}
    for row in rows:
        name = row["kernel"]
        if name not in points:
            kernel_order.append(name)
            points[name] = ([], [])
        points[name][0].append(row["size"])
        points[name][1].append(row["gflops"])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in kernel_order:
        sizes, gflops = points[name]
        ax.plot(sizes, gflops, marker="o", markersize=5, linewidth=2,
                color=KERNEL_COLORS.get(name, "#257de0"), label=name)

    all_sizes = sorted(set(row["size"] for row in rows))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(all_sizes)
    ax.set_xticklabels([str(s) for s in all_sizes])
    ax.set_xlabel("Matrix size (M = N = K)")
    ax.set_ylabel("GFLOPS (log scale)")
    ax.set_title("Throughput vs matrix size", loc="left")
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    remove_spines(ax, ["top", "right"])
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()

    out_path = os.path.join(OUT_DIR, "gflops_vs_size.png")
    fig.savefig(out_path, dpi=150)
    print("Wrote", out_path)


def write_markdown_table(rows, size):
    lines = [
        f"Results at M = N = K = {size}:",
        "",
        "| Kernel | Time (ms) | GFLOPS | % of cuBLAS | Max abs error |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["size"] == size:
            lines.append(f"| {row['kernel']} | {row['time_ms']:.3f} | {row['gflops']:.1f} "
                         f"| {row['pct_of_cublas']:.1f}% | {row['max_abs_error']:.1e} |")

    out_path = os.path.join(OUT_DIR, "table.md")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote", out_path)


def main():
    rows = load_rows(CSV_PATH)

    for row in rows:
        if not row["passed"]:
            print(f"WARNING: {row['kernel']} failed the correctness check at size {row['size']}")

    largest_size = max(row["size"] for row in rows)
    plot_pct_of_cublas(rows, largest_size)
    plot_gflops_vs_size(rows)
    write_markdown_table(rows, largest_size)


if __name__ == "__main__":
    main()
