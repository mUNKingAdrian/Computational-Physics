"""PHYS 215 Lab 9: one-dimensional diffusion by finite differences and random walks.

Run from this folder with:
    python lab9.py
    quarto render lab9.qmd --to pdf

The calculation uses NumPy; all figures are made with CERN ROOT / PyROOT.
"""
from pathlib import Path
import csv
import json

import numpy as np
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetOptStat(0)
ROOT.gStyle.SetTitleFontSize(0.04)

BASE = Path(__file__).resolve().parent
FIGURES = BASE / "figures"
DATA = BASE / "data"
RESULTS = BASE / "results.md"
CODE = BASE / "code.md"

# A walker moves one lattice spacing left or right per time step.  In one
# dimension, <x^2> = n*DX^2 = 2*D*t, so D = DX^2/(2*DT).
DX = 1.0
DT = 1.0
DIFFUSION = DX**2 / (2.0 * DT)
ALPHA = DIFFUSION * DT / DX**2
STEPS = 800
N_WALKERS = 100_000
SEED = 21509
HALF_BINS = 850
SNAPSHOTS = (50, 200, 800)
X = np.arange(-HALF_BINS, HALF_BINS + 1, dtype=float) * DX
ORIGIN = HALF_BINS


def write_csv(path: Path, header: tuple[str, ...], rows: np.ndarray) -> None:
    np.savetxt(path, rows, delimiter=",", header=",".join(header), comments="")


def evolve_diffusion() -> tuple[dict[int, np.ndarray], list[dict[str, float]]]:
    """Advance the explicit 1D diffusion equation from a point deposit."""
    rho = np.zeros(X.size, dtype=float)
    rho[ORIGIN] = 1.0 / DX
    profiles: dict[int, np.ndarray] = {0: rho.copy()}
    metrics = []
    sample_steps = set(SNAPSHOTS)

    for step in range(1, STEPS + 1):
        next_rho = rho.copy()
        next_rho[1:-1] = rho[1:-1] + ALPHA * (
            rho[2:] - 2.0 * rho[1:-1] + rho[:-2]
        )
        rho = next_rho
        if step in sample_steps:
            profiles[step] = rho.copy()
            probability = rho * DX
            mass = float(probability.sum())
            mean = float(np.sum(X * probability))
            variance = float(np.sum((X - mean) ** 2 * probability))
            metrics.append({
                "step": step,
                "time": step * DT,
                "mass": mass,
                "mean": mean,
                "variance": variance,
                "expected_variance": 2.0 * DIFFUSION * step * DT,
            })
    return profiles, metrics


def evolve_walkers() -> tuple[dict[int, np.ndarray], list[dict[str, float]]]:
    """Simulate independent symmetric unit-step walkers and bin their positions."""
    rng = np.random.default_rng(SEED)
    positions = np.zeros(N_WALKERS, dtype=np.int32)
    profiles: dict[int, np.ndarray] = {0: np.zeros(X.size, dtype=float)}
    profiles[0][ORIGIN] = 1.0 / DX
    metrics = []
    sample_steps = set(SNAPSHOTS)

    for step in range(1, STEPS + 1):
        positions += np.where(rng.integers(0, 2, size=N_WALKERS) == 0, -1, 1)
        if step in sample_steps:
            counts = np.bincount(positions + ORIGIN, minlength=X.size)
            density = counts.astype(float) / (N_WALKERS * DX)
            profiles[step] = density
            mean = float(positions.mean() * DX)
            variance = float(positions.var(ddof=0) * DX**2)
            metrics.append({
                "step": step,
                "time": step * DT,
                "mass": float(density.sum() * DX),
                "mean": mean,
                "variance": variance,
                "expected_variance": 2.0 * DIFFUSION * step * DT,
            })
    return profiles, metrics


def make_profiles_figure(pde: dict[int, np.ndarray], walkers: dict[int, np.ndarray]) -> None:
    canvas = ROOT.TCanvas("diffusion_profiles", "Diffusion profiles", 1000, 700)
    frame = ROOT.TH2D("profile_frame", ";x (length units);Probability density", 100,
                      -100.0, 100.0, 100, 0.0, 0.11)
    frame.SetDirectory(0)
    frame.Draw()
    colors = (ROOT.kBlue + 1, ROOT.kOrange + 7, ROOT.kGreen + 2)
    keep = [frame]
    legend = ROOT.TLegend(0.60, 0.69, 0.88, 0.88)
    legend.SetBorderSize(0)
    legend.SetFillStyle(0)
    for step, color in zip(SNAPSHOTS, colors):
        sel = np.abs(X) <= 100
        gx = np.ascontiguousarray(X[sel], dtype="d")
        gy = np.ascontiguousarray(pde[step][sel], dtype="d")
        graph = ROOT.TGraph(gx.size, gx, gy)
        graph.SetLineColor(color)
        graph.SetLineWidth(3)
        graph.Draw("L SAME")
        graph_mc = ROOT.TGraph(gx.size, gx, np.ascontiguousarray(walkers[step][sel], dtype="d"))
        graph_mc.SetMarkerColor(color)
        graph_mc.SetMarkerStyle(20)
        graph_mc.SetMarkerSize(0.55)
        graph_mc.Draw("P SAME")
        legend.AddEntry(graph, f"Finite difference, t={step:g}", "l")
        legend.AddEntry(graph_mc, f"Random walk, t={step:g}", "p")
        keep.extend([graph, graph_mc])
    legend.Draw()
    canvas.SetGrid()
    canvas.SaveAs(str(FIGURES / "profiles.png"))
    canvas.Close()


def make_snapshots_figure(pde: dict[int, np.ndarray], walkers: dict[int, np.ndarray]) -> None:
    canvas = ROOT.TCanvas("diffusion_snapshots", "Diffusion snapshots", 1350, 450)
    canvas.Divide(3, 1)
    keep = []
    for pad, step in enumerate(SNAPSHOTS, start=1):
        canvas.cd(pad)
        width = max(12.0, 4.0 * np.sqrt(2.0 * DIFFUSION * step * DT))
        selected = np.abs(X) <= width
        gx = np.ascontiguousarray(X[selected], dtype="d")
        pde_y = np.ascontiguousarray(pde[step][selected], dtype="d")
        mc_y = np.ascontiguousarray(walkers[step][selected], dtype="d")
        frame = ROOT.TH2D(f"snapshot_frame_{step}",
                          f"t={step:g};x (length units);Probability density",
                          100, -width, width, 100, 0.0, float(max(pde_y.max(), mc_y.max()) * 1.25))
        frame.SetDirectory(0)
        frame.Draw()
        g_pde = ROOT.TGraph(gx.size, gx, pde_y)
        g_pde.SetLineColor(ROOT.kBlue + 1)
        g_pde.SetLineWidth(3)
        g_pde.Draw("L SAME")
        g_mc = ROOT.TGraph(gx.size, gx, mc_y)
        g_mc.SetMarkerColor(ROOT.kRed + 1)
        g_mc.SetMarkerStyle(20)
        g_mc.SetMarkerSize(0.65)
        g_mc.Draw("P SAME")
        legend = ROOT.TLegend(0.55, 0.75, 0.88, 0.88)
        legend.SetBorderSize(0)
        legend.AddEntry(g_pde, "Finite difference", "l")
        legend.AddEntry(g_mc, "Random walk", "p")
        legend.Draw()
        keep.extend([frame, g_pde, g_mc, legend])
    canvas.SaveAs(str(FIGURES / "snapshots.png"))
    canvas.Close()


def make_variance_figure(pde_metrics: list[dict[str, float]], mc_metrics: list[dict[str, float]]) -> None:
    times = np.asarray([m["time"] for m in pde_metrics], dtype="d")
    pde_var = np.asarray([m["variance"] for m in pde_metrics], dtype="d")
    mc_var = np.asarray([m["variance"] for m in mc_metrics], dtype="d")
    theory = np.asarray([m["expected_variance"] for m in pde_metrics], dtype="d")
    canvas = ROOT.TCanvas("diffusion_variance", "Diffusion variance", 900, 650)
    frame = ROOT.TH2D("variance_frame", ";time;Mean-square displacement (length units^{2})",
                      100, 0.0, STEPS * DT * 1.05, 100, 0.0, float(theory[-1] * 1.12))
    frame.SetDirectory(0)
    frame.Draw()
    g_theory = ROOT.TGraph(times.size, times, theory)
    g_theory.SetLineColor(ROOT.kBlack)
    g_theory.SetLineStyle(2)
    g_theory.SetLineWidth(3)
    g_theory.Draw("L SAME")
    g_pde = ROOT.TGraph(times.size, times, pde_var)
    g_pde.SetLineColor(ROOT.kBlue + 1)
    g_pde.SetLineWidth(3)
    g_pde.Draw("L SAME")
    g_mc = ROOT.TGraph(times.size, times, mc_var)
    g_mc.SetMarkerColor(ROOT.kRed + 1)
    g_mc.SetMarkerStyle(20)
    g_mc.SetMarkerSize(1.2)
    g_mc.Draw("P SAME")
    legend = ROOT.TLegend(0.56, 0.72, 0.88, 0.88)
    legend.SetBorderSize(0)
    legend.AddEntry(g_theory, "2Dt", "l")
    legend.AddEntry(g_pde, "Finite difference", "l")
    legend.AddEntry(g_mc, "Random walk", "p")
    legend.Draw()
    canvas.SetGrid()
    canvas.SaveAs(str(FIGURES / "variance.png"))
    canvas.Close()


def write_report_data(pde: dict[int, np.ndarray], walkers: dict[int, np.ndarray],
                      pde_metrics: list[dict[str, float]], mc_metrics: list[dict[str, float]]) -> None:
    rows = []
    for step in (0, *SNAPSHOTS):
        rows.extend(np.column_stack((np.full(X.size, step * DT), X, pde[step], walkers[step])))
    write_csv(DATA / "profiles.csv", ("time", "x", "finite_difference_density", "random_walk_density"),
              np.asarray(rows, dtype=float))

    with (DATA / "moments.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("time", "method", "mass", "mean", "variance", "expected_variance"))
        for method, records in (("Finite difference", pde_metrics), ("Random walk", mc_metrics)):
            for m in records:
                writer.writerow((m["time"], method, m["mass"], m["mean"], m["variance"], m["expected_variance"]))

    result = {
        "parameters": {"dx": DX, "dt": DT, "D": DIFFUSION, "alpha": ALPHA,
                       "steps": STEPS, "walkers": N_WALKERS, "seed": SEED,
                       "boundary": "zero-flux is not imposed; boundaries remain outside the diffusion front",
                       "random_walk": "independent left/right unit steps, equal probability"},
        "finite_difference": pde_metrics,
        "random_walk": mc_metrics,
    }
    (DATA / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = [
        "## Computed results", "",
        f"The diffusion coefficient is **D = {DIFFUSION:g} length²/time**. The finite-difference coefficient "
        f"is α = D Δt/(Δx)² = **{ALPHA:.2f}**, at the 1D stability limit. The random-walk seed is {SEED}, "
        f"with {N_WALKERS:,} walkers.", "",
        "| Time | Method | Total cream | Mean position | Variance | 2Dt |", "|---:|:---|---:|---:|---:|---:|",
    ]
    for method, records in (("Finite difference", pde_metrics), ("Random walk", mc_metrics)):
        for m in records:
            lines.append(f"| {m['time']:.0f} | {method} | {m['mass']:.6f} | {m['mean']:.4f} | "
                         f"{m['variance']:.4f} | {m['expected_variance']:.4f} |")
    lines += ["", "The complete parameter record is in `data/verification.json`; sampled concentration profiles "
              "are in `data/profiles.csv`."]
    RESULTS.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    pde, pde_metrics = evolve_diffusion()
    walkers, mc_metrics = evolve_walkers()
    make_profiles_figure(pde, walkers)
    make_snapshots_figure(pde, walkers)
    make_variance_figure(pde_metrics, mc_metrics)
    write_report_data(pde, walkers, pde_metrics, mc_metrics)
    CODE.write_text("```python\n" + Path(__file__).read_text(encoding="utf-8") + "```\n", encoding="utf-8")
    print(f"Generated ROOT figures and data in {BASE}")


if __name__ == "__main__":
    main()
