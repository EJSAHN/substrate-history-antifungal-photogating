"""Descriptive fluorescence normalization and radial sensitivity analyses.

Requires Python 3 and NumPy. Run from the folder containing this script:
    python roi_annuli.py --input path/to/fluorescence --out new_results
Input: 36 calibrated A1-D9 pixel exports, e.g. A1_F_pixelSpectra.csv.
These exports are available from the corresponding author on request.

roi_plates.csv and roi_contrasts.csv report radial NFI comparisons.
Region codes give bounds in percent of each ROI's maximum pixel radius.
Disks include both bounds. Rings exclude the lower bound. The peripheral
region begins at 80%. No plug location or physical distance is inferred.
Delta is UV70 minus UV0. Paired intervals refer to delta minus disk delta.
Intervals are pointwise percentile 95% CIs from 10,000 whole-plate draws
per group (seed 42) shared across regions, metrics and bands.

signal_plates.csv and signal_changes.csv describe the original disk and
periphery using mean NFI, mean focal signal and mean summed signal.
Sum and normalization are over 60 bands per pixel before averaging.
Signals use the calibrated export scale. They lack absolute radiometric
units. Ratios are formed per plate. Percent changes use UV0 group means.
pooled_spectrum.csv weights the 36 whole-ROI mean NFI spectra equally.
roi_sources.csv records input hashes. All sensitivity analyses are
exploratory and use the same plates and focal bands as the main analysis.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np


BANDS = [518.8, 717.9]
REGIONS = ["disk_00_30", "ring_10_30", "ring_20_30", "ring_30_50"]
METRICS = ["inner_nfi", "peripheral_nfi", "peripheral_to_inner"]
COMPARISONS = [("EtOH", "A", "B"), ("PhSOFA", "C", "D")]
SIGNALS = [(name, band) for name in ["nfi", "band_signal"] for band in BANDS]
SIGNALS.append(("total_signal", None))
SIGNAL_METRICS = ["disk", "periphery", "peripheral_to_disk"]


def load_plate(path, reference_grid):
    with path.open(encoding="utf-8-sig") as infile:
        header = next(csv.reader(infile))
        data = np.loadtxt(infile, delimiter=",", ndmin=2)
    if header[:2] != ["row", "col"] or len(header) != 62 or data.shape[1] != 62:
        raise ValueError(f"Expected coordinates and 60 bands: {path}")
    grid = [float(band) for band in header[2:]]
    if (grid[0] != 438.2 or grid[-1] != 717.9 or not np.all(np.diff(grid) > 0)
            or (reference_grid is not None and grid != reference_grid)):
        raise ValueError(f"Inconsistent spectral grid: {path}")
    xy, signal = data[:, :2], data[:, 2:]
    if not np.isfinite(data).all() or len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError(f"Nonfinite values or duplicate coordinates: {path}")
    totals = signal.sum(axis=1, keepdims=True)
    radius = np.linalg.norm(xy - xy.mean(axis=0), axis=1)
    if (totals <= 0).any() or radius.max() <= 0:
        raise ValueError(f"Degenerate pixel spectrum or ROI: {path}")
    band_ids = [grid.index(w) for w in BANDS]
    spectrum = signal / totals
    nfi = spectrum[:, band_ids]
    rho = radius / radius.max()
    disk, edge = rho <= 0.30, rho >= 0.80
    masks = [disk, disk & (rho > 0.10), disk & (rho > 0.20),
             (rho > 0.30) & (rho <= 0.50)]
    if min(mask.sum() for mask in [*masks, edge]) < 2:
        raise ValueError(f"Insufficient spatial coverage: {path}")
    outer = nfi[edge].mean(axis=0)
    measurements, counts = [], []
    for mask in masks:
        inner = nfi[mask].mean(axis=0)
        if (inner <= 0).any():
            raise ValueError(f"Nonpositive regional denominator: {path}")
        measurements.append(np.column_stack((inner, outer, outer / inner)))
        counts.append((len(rho), mask.sum(), edge.sum(), (disk & ~mask).sum()))
    components = np.column_stack([nfi, signal[:, band_ids], totals])
    disk_mean, edge_mean = (components[zone].mean(0) for zone in (disk, edge))
    if (disk_mean <= 0).any() or (edge_mean <= 0).any():
        raise ValueError(f"Nonpositive regional signal: {path}")
    values = np.column_stack([disk_mean, edge_mean, edge_mean / disk_mean])
    return grid, np.stack(measurements), counts, values, spectrum.mean(0)


def summarize(condition, low, high):
    # Each draw resamples whole plates separately within the two dose groups.
    # One set of draw indices is shared across masks, bands and metrics.
    draws = np.random.default_rng(42).integers(9, size=(10000, 2, 9))
    boot = high[draws[:, 1]].mean(1) - low[draws[:, 0]].mean(1)
    avg_low, avg_high = low.mean(0), high.mean(0)
    effect = avg_high - avg_low
    ci = np.quantile(boot, [0.025, 0.975], axis=0)
    paired_ci = np.quantile(boot - boot[:, :1], [0.025, 0.975], axis=0)
    for i, region in enumerate(REGIONS):
        for j, band in enumerate(BANDS):
            for k, metric in enumerate(METRICS):
                idx = (i, j, k)
                yield [condition, band, region, metric, len(low), len(high),
                       avg_low[idx], avg_high[idx], effect[idx], *ci[:, i, j, k],
                       effect[idx] - effect[0, j, k], *paired_ci[:, i, j, k]]


def write_csv(path, header, rows):
    with path.open("x", newline="", encoding="utf-8") as outfile:
        writer = csv.writer(outfile, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Pixel CSV folder")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    grid = None
    plate_rows, contrast_rows, sources = [], [], []
    signal_rows, changes, spectra = [], [], []
    for condition, g0, g70 in COMPARISONS:
        arrays, group_means = [], []
        for letter, dose in [(g0, 0), (g70, 70)]:
            per_group, signals = [], []
            for plate_num in range(1, 10):
                plate = f"{letter}{plate_num}"
                path = args.input / f"{plate}_F_pixelSpectra.csv"
                grid, values, counts, component, spectrum = load_plate(path, grid)
                per_group.append(values)
                signals.append(component)
                spectra.append(spectrum)
                for (name, band), row in zip(SIGNALS, component):
                    signal_rows.append([plate, condition, dose, name, band, *row])
                sources.append([plate, path.name, hashlib.sha256(path.read_bytes()).hexdigest()])
                for i, region in enumerate(REGIONS):
                    for j, band in enumerate(BANDS):
                        plate_rows.append([plate, condition, dose, band, region,
                                           *counts[i], *values[i, j]])
            arrays.append(np.stack(per_group))
            group_means.append(np.mean(signals, axis=0))
        contrast_rows.extend(summarize(condition, *arrays))
        for j, (name, band) in enumerate(SIGNALS):
            for k, metric in enumerate(SIGNAL_METRICS):
                a, b = (g[j, k] for g in group_means)
                changes.append([condition, name, band, metric, a, b, b - a, 100*(b/a - 1)])
    args.out.mkdir(exist_ok=False, parents=True)
    write_csv(args.out / "roi_plates.csv",
              ["plate", "condition", "nominal_fluence_mJ_cm2", "wavelength_nm", "region",
               "n_roi", "n_inner", "n_peripheral", "n_disk_omitted", *METRICS], plate_rows)
    write_csv(args.out / "roi_contrasts.csv",
              ["condition", "wavelength_nm", "region", "metric", "n0", "n70",
               "mean_uv0", "mean_uv70", "delta", "ci_low", "ci_high",
               "delta_minus_disk", "paired_ci_low", "paired_ci_high"], contrast_rows)
    write_csv(args.out / "roi_sources.csv", ["plate", "file", "sha256"], sources)
    write_csv(args.out / "signal_plates.csv",
              ["plate", "condition", "nominal_fluence_mJ_cm2", "signal",
               "wavelength_nm", *SIGNAL_METRICS], signal_rows)
    write_csv(args.out / "signal_changes.csv",
              ["condition", "signal", "wavelength_nm", "metric", "mean_uv0",
               "mean_uv70", "delta", "change_percent"], changes)
    pooled = np.mean(spectra, axis=0)
    write_csv(args.out / "pooled_spectrum.csv",
              ["wavelength_nm", "mean_whole_roi_nfi", "percent_of_peak"],
              zip(grid, pooled, 100 * pooled / pooled.max()))


if __name__ == "__main__":
    main()
