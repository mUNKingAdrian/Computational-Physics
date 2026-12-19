"""PHYS 215 Lab 6: Model Earth's orbit around a fixed Sun.

The program uses AU for distance and years for time.
GM = 4*pi**2 gives an ideal one-year orbit, not an exact model of Earth.
"""
from pathlib import Path
import csv
import json
from tempfile import TemporaryDirectory
from math import ceil, hypot, isfinite, pi, sqrt
import numpy as np

BASE = Path(__file__).resolve().parent
FIGURES = BASE / "figures"
GM = 4*pi**2  # AU**3 / year**2 for the fixed, one-solar-mass Sun


PLANETS = {
    "Mercury": {"mass_kg": 2.4e23, "radius_AU": 0.38709927, "eccentricity": 0.20563593},
    "Venus":   {"mass_kg": 4.9e24, "radius_AU": 0.72333566, "eccentricity": 0.00677672},
    "Earth":   {"mass_kg": 6.0e24, "radius_AU": 1.00000261, "eccentricity": 0.01671123},
    "Mars":    {"mass_kg": 6.6e23, "radius_AU": 1.52371034, "eccentricity": 0.09339410},
    "Jupiter": {"mass_kg": 1.9e27,"radius_AU": 5.20288700, "eccentricity": 0.04838624},
    "Saturn":  {"mass_kg": 5.7e26, "radius_AU": 9.53667594, "eccentricity": 0.05386179},
    "Uranus":  {"mass_kg": 8.8e25, "radius_AU": 19.18916464,"eccentricity": 0.04725744},
    "Neptune": {"mass_kg": 1.03e26, "radius_AU": 30.06992276,"eccentricity": 0.00859048},
    "Pluto":   {"mass_kg": 1.303e22,"radius_AU": 39.48168677,"eccentricity": 0.24880766},
}


def planet_initial_conditions(name, gm=GM):
    """Return integrator keyword arguments for a planet starting at perihelion.

    Each idealized orbit starts on +x and moves counterclockwise in one plane.
    These are chosen starting phases, not the planets' positions on a date.
    Planet mass is catalog data; it cancels from the fixed-Sun acceleration.
    """
    key = name.strip().title()
    if key not in PLANETS:
        raise ValueError("Choose one of: " + ", ".join(PLANETS))
    if not isfinite(gm) or gm <= 0:
        raise ValueError("GM must be finite and positive.")
    a = PLANETS[key]["radius_AU"]
    e = PLANETS[key]["eccentricity"]
    perihelion = a*(1-e)
    speed = sqrt(gm*(1+e)/(a*(1-e)))
    return {"x0": perihelion, "y0": 0.0, "vx0": 0.0, "vy0": speed}


def radius(x, y):
    """Return the distance from the Sun in AU."""
    return hypot(x, y)


def acceleration(x, y, gm=GM):
    """Return the x and y acceleration toward the Sun."""
    r = radius(x, y)
    if r == 0:
        raise ValueError("Gravity is singular at the Sun's center.")
    return -gm*x/r**3, -gm*y/r**3


def euler_cromer(dt=0.001, t_end=1.0, x0=1.0, y0=0.0,
                 vx0=0.0, vy0=2*pi, gm=GM):
    """Calculate the orbit, updating speed before position.

    Distance is in AU, time in years, and speed in AU/year. Defaults give an
    ideal circular orbit, not Earth's measured orbit. The last step may be
    shortened to reach t_end.
    """
    if not all(isfinite(v) for v in (dt, t_end, x0, y0, vx0, vy0, gm)):
        raise ValueError("All inputs must be finite.")
    if dt <= 0 or t_end <= 0 or gm <= 0:
        raise ValueError("dt, t_end, and GM must be positive.")
    x, y, vx, vy = x0, y0, vx0, vy0
    acceleration(x, y, gm)  # Reject a singular initial state.
    states = [(0.0, x, y, vx, vy, radius(x, y))]
    for n in range(ceil(t_end/dt)):
        time = states[-1][0]
        next_time = min((n+1)*dt, t_end)
        h = next_time-time
        if h <= 0:
            break
        ax, ay = acceleration(x, y, gm)  # Uses r_n from the old position.
        vx = vx+ax*h
        vy = vy+ay*h
        x = x+vx*h  # Uses the newly updated velocities.
        y = y+vy*h
        r = radius(x, y)  # This is r_(n+1), used at the next step.
        if r == 0:
            raise ValueError("Trajectory reached the point-mass singularity.")
        states.append((next_time, x, y, vx, vy, r))
    return states


def trajectory_arrays(states):
    """Return arrays for time, position, velocity, and distance.

    Each array includes the starting values and works with ROOT plots.
    """
    data = np.asarray(states, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 6 or data.shape[0] == 0:
        raise ValueError("Expected orbital states with six columns.")
    return tuple(np.ascontiguousarray(data[:, column]) for column in range(6))


def orbital_shape(r):
    """Estimate orbit axes and eccentricity from sampled distances.

    Assumes an ellipse with the Sun at one focus. Samples should include the
    closest and farthest points. A partial orbit can give poor estimates.
    """
    distances = np.asarray(r, dtype=np.float64)
    if (distances.ndim != 1 or distances.size < 2
            or not np.all(np.isfinite(distances)) or np.any(distances <= 0)):
        raise ValueError("Provide at least two finite positive orbital distances.")
    perihelion = float(np.min(distances))
    aphelion = float(np.max(distances))
    a = (aphelion+perihelion)/2
    b = sqrt(perihelion*aphelion)
    eccentricity = (aphelion-perihelion)/(aphelion+perihelion)
    return {
        "perihelion_AU": perihelion,
        "aphelion_AU": aphelion,
        "semi_major_axis_AU": a,
        "semi_minor_axis_AU": b,
        "eccentricity": eccentricity,
    }


def orbit_diagnostics(states, gm=GM):
    """Measure radius, specific-energy error, and angular-momentum error."""
    energies = [0.5*(vx*vx+vy*vy)-gm/r for _, x, y, vx, vy, r in states]
    angular_momenta = [x*vy-y*vx for _, x, y, vx, vy, r in states]
    radii = [state[5] for state in states]
    e0, l0 = energies[0], angular_momenta[0]
    return {
        "minimum_radius_AU": min(radii),
        "maximum_radius_AU": max(radii),
        **orbital_shape(radii),
        "initial_specific_energy_AU2_per_year2": e0,
        "max_absolute_specific_energy_error": max(abs(e-e0) for e in energies),
        "initial_specific_angular_momentum_AU2_per_year": l0,
        "max_absolute_specific_angular_momentum_error": max(abs(l-l0) for l in angular_momenta),
        "distance_from_start_at_end_AU": hypot(states[-1][1]-states[0][1],
                                               states[-1][2]-states[0][2]),
    }


def write_trajectory(states, base=BASE):
    """Save one row for each time step, including the updated distance."""
    with (Path(base)/"earth_orbit.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_year", "x_AU", "y_AU", "vx_AU_per_year",
                         "vy_AU_per_year", "r_AU"])
        writer.writerows(states)


def plot_orbit(x, y, base=BASE):
    """Plot the calculated orbit with ROOT using equal axis scales.

    ROOT is imported only when a plot is made, so calculations can be used
    without loading the plotting library.
    """
    import ROOT

    ROOT.gROOT.SetBatch(True)
    ROOT.gStyle.SetOptStat(0)
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) < 2:
        raise ValueError("Provide matching one-dimensional x and y arrays.")
    prepare_output_folder(base)
    canvas = ROOT.TCanvas("earth_orbit_canvas", "Earth orbit", 900, 900)
    canvas.SetCanvasSize(900, 900)
    # Equal physical frame dimensions and equal limits preserve circular shape.
    canvas.SetLeftMargin(0.13)
    canvas.SetRightMargin(0.07)
    canvas.SetBottomMargin(0.13)
    canvas.SetTopMargin(0.07)
    canvas.SetGrid()
    limit = 1.2*max(float(np.max(np.abs(x))), float(np.max(np.abs(y))), 1.0)
    frame = canvas.DrawFrame(-limit, -limit, limit, limit,
                             "Earth orbit: Euler-Cromer;x (AU);y (AU)")
    frame.GetXaxis().SetTitleOffset(1.2)
    frame.GetYaxis().SetTitleOffset(1.4)
    phase = np.linspace(0, 2*pi, 721)
    reference = ROOT.TGraph(len(phase), np.ascontiguousarray(np.cos(phase)),
                            np.ascontiguousarray(np.sin(phase)))
    reference.SetLineColor(ROOT.kGray+2)
    reference.SetLineStyle(2)
    reference.SetLineWidth(2)
    reference.Draw("L SAME")
    orbit = ROOT.TGraph(len(x), x, y)
    orbit.SetLineColor(ROOT.kBlue+1)
    orbit.SetLineWidth(2)
    orbit.Draw("L SAME")
    sun = ROOT.TMarker(0, 0, 29)
    sun.SetMarkerColor(ROOT.kOrange+7)
    sun.SetMarkerSize(3)
    sun.Draw()
    start = ROOT.TMarker(float(x[0]), float(y[0]), 20)
    start.SetMarkerColor(ROOT.kGreen+2)
    start.SetMarkerSize(1.2)
    start.Draw()
    legend = ROOT.TLegend(0.15, 0.76, 0.52, 0.90)
    legend.SetBorderSize(0)
    legend.SetFillStyle(0)
    legend.SetTextSize(0.027)
    legend.AddEntry(orbit, "Euler-Cromer orbit", "l")
    legend.AddEntry(reference, "Ideal circle: r = 1 AU", "l")
    legend.AddEntry(sun, "Sun", "p")
    legend.AddEntry(start, "Earth at t = 0", "p")
    legend.Draw()
    output = Path(base)/"figures"/"earth_orbit.png"
    canvas.SaveAs(str(output))
    canvas.Close()
    return output


def animate_orbit(t, x, y, base=BASE, frame_count=101, delay_cs=6, live=True):
    """Show and save a ROOT animation with Earth red and its trail blue.

    The 800 x 800 canvas and equal axis scales preserve the orbit's shape.
    delay_cs is the display delay in hundredths of a second, not a time step.
    Frames come from the calculated orbit.
    """
    import ROOT

    t, x, y = (np.ascontiguousarray(a, dtype=np.float64) for a in (t, x, y))
    if (any(a.ndim != 1 for a in (t, x, y)) or len(t) < 2
            or len(t) != len(x) or len(t) != len(y)
            or not all(np.all(np.isfinite(a)) for a in (t, x, y))
            or np.any(np.diff(t) <= 0)):
        raise ValueError("Provide matching finite arrays and increasing times.")
    if not isinstance(frame_count, int) or frame_count < 2:
        raise ValueError("frame_count must be an integer of at least 2.")
    if not isinstance(delay_cs, int) or delay_cs < 1:
        raise ValueError("delay_cs must be a positive integer.")
    prepare_output_folder(base)
    ROOT.gROOT.SetBatch(not live)
    ROOT.gStyle.SetOptStat(0)
    canvas = ROOT.TCanvas("earth_animation_canvas", "Earth orbit animation", 800, 800)
    canvas.SetCanvasSize(800, 800)
    canvas.SetLeftMargin(0.13)
    canvas.SetRightMargin(0.07)
    canvas.SetBottomMargin(0.13)
    canvas.SetTopMargin(0.07)
    canvas.SetGrid()
    limit = 1.25*max(float(np.max(np.abs(x))), float(np.max(np.abs(y))), 1.0)
    frame = canvas.DrawFrame(-limit, -limit, limit, limit,
                             "Earth orbit animation;x (AU);y (AU)")
    frame.GetXaxis().SetTitleOffset(1.2)
    frame.GetYaxis().SetTitleOffset(1.4)
    full_orbit = ROOT.TGraph(len(x), x, y)
    full_orbit.SetLineColor(ROOT.kGray+1)
    full_orbit.SetLineStyle(2)
    full_orbit.Draw("L SAME")
    trail = ROOT.TGraph()
    trail.SetLineColor(ROOT.kBlue+1)
    trail.SetLineWidth(3)
    trail.Draw("L SAME")
    sun = ROOT.TMarker(0, 0, 29)
    sun.SetMarkerColor(ROOT.kOrange+7)
    sun.SetMarkerSize(3)
    sun.Draw()
    earth = ROOT.TMarker(float(x[0]), float(y[0]), 20)
    earth.SetMarkerColor(ROOT.kRed+1)
    earth.SetMarkerSize(1.8)
    earth.Draw()
    legend = ROOT.TLegend(0.15, 0.78, 0.49, 0.91)
    legend.SetFillStyle(0)
    legend.SetBorderSize(0)
    legend.SetTextSize(0.027)
    legend.AddEntry(earth, "Earth: current position", "p")
    legend.AddEntry(trail, "Path traveled", "l")
    legend.AddEntry(sun, "Sun (fixed)", "p")
    legend.Draw()
    time_label = ROOT.TLatex()
    time_label.SetNDC(True)
    time_label.SetTextSize(0.027)
    time_label.SetText(0.65, 0.87, "")
    time_label.Draw()
    indices = np.unique(np.searchsorted(t, np.linspace(t[0], t[-1],
                                                      min(frame_count, len(t)))))
    output = Path(base)/"figures"/"earth_orbit.gif"
    # Write a fresh temporary GIF to avoid appending frames from an earlier run.
    # ROOT's final ++delay++ option makes the completed GIF loop indefinitely.
    try:
        with TemporaryDirectory(prefix="orbit_frames_", dir=output.parent) as temporary:
            animation = Path(temporary)/"earth_orbit.gif"
            previous = -1
            for number, index in enumerate(indices):
                if live:
                    ROOT.gSystem.ProcessEvents()
                    if not ROOT.gROOT.GetListOfCanvases().FindObject("earth_animation_canvas"):
                        return None  # Closed early; keep the previous saved GIF.
                for j in range(previous+1, int(index)+1):
                    trail.SetPoint(j, float(x[j]), float(y[j]))
                previous = int(index)
                earth.SetX(float(x[index]))
                earth.SetY(float(y[index]))
                time_label.SetTitle(f"t = {t[index]:.3f} yr")
                canvas.Modified()
                canvas.Update()
                option = f"++{delay_cs}++" if number == len(indices)-1 else f"+{delay_cs}"
                canvas.Print(str(animation)+option)
                if live:
                    ROOT.gSystem.ProcessEvents()
                    ROOT.gSystem.Sleep(delay_cs*10)
            # Some GIF readers only check for looping before the first frame.
            # ROOT writes the loop directive near the last frame; move it to
            # the header without changing any of the ROOT-rendered pixels.
            data = animation.read_bytes()
            loop = b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00"
            location = data.find(loop)
            if location >= 0:
                data = data[:location]+data[location+len(loop):]
            table_size = 3*(2**((data[10] & 7)+1)) if data[10] & 128 else 0
            header_end = 13+table_size
            data = b"GIF89a"+data[6:header_end]+loop+data[header_end:]
            animation.write_bytes(data)
            animation.replace(output)
        if live:
            print("Animation finished. Close the ROOT window to finish the program.")
            while ROOT.gROOT.GetListOfCanvases().FindObject("earth_animation_canvas"):
                ROOT.gSystem.ProcessEvents()
                ROOT.gSystem.Sleep(20)
    finally:
        if ROOT.gROOT.GetListOfCanvases().FindObject("earth_animation_canvas"):
            canvas.Close()
    return output


def prepare_output_folder(base=BASE):
    """Create the folder for saved plots."""
    (Path(base) / "figures").mkdir(parents=True, exist_ok=True)


def write_results(record, base=BASE):
    """Write calculated results as a Markdown table for the report."""
    rows = []
    for run in record["runs"]:
        rows.append(f'| {run["dt_year"]:g} | {run["minimum_radius_AU"]:.6f} | '
                    f'{run["maximum_radius_AU"]:.6f} | '
                    f'{run["max_absolute_specific_energy_error"]:.3e} | '
                    f'{run["distance_from_start_at_end_AU"]:.3e} |')
    shape_rows = [
        f'| {run["dt_year"]:g} | {run["semi_major_axis_AU"]:.9f} | '
        f'{run["semi_minor_axis_AU"]:.9f} | {run["eccentricity"]:.8f} |'
        for run in record["runs"]
    ]
    (Path(base) / "results.md").write_text(
        "| Step (yr) | Closest distance (AU) | Farthest distance (AU) | Energy error | Distance from start (AU) |\n"
        "|---:|---:|---:|---:|---:|\n" + "\n".join(rows) + "\n\n"
        "Energy error is in AU$^2$/yr$^2$. The distance from the starting point "
        "shows how far the planet ends from where it began after one model year. "
        "These results check the ideal circular-orbit example, not real Earth data.\n\n"
        "Estimated orbit shape from the closest and farthest distances:\n\n"
        "| Step (yr) | Long axis a (AU) | Short axis b (AU) | Eccentricity e |\n"
        "|---:|---:|---:|---:|\n" + "\n".join(shape_rows) + "\n\n"
        "The starting orbit is circular: a=b=1 AU and e=0. Calculation error "
        "causes the small nonzero eccentricity estimate. It gets smaller with "
        "shorter time steps. The estimates need both the closest and farthest "
        "points; they are not an exact fit to an oval.\n",
        encoding="utf-8",
    )


def write_verification(record, base=BASE):
    """Save the model settings and calculation checks."""
    (Path(base) / "verification.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )


def write_code_appendix(base=BASE):
    """Add this Python file to the report as an appendix."""
    source = Path(__file__).read_text(encoding="utf-8")
    (Path(base) / "code.md").write_text(
        "```python\n" + source + "\n```\n", encoding="utf-8"
    )


def main(live=True):
    """Calculate the orbit, save its files, and check the results."""
    prepare_output_folder()
    steps = (0.001, 0.0005, 0.00025)
    runs = []
    for dt in steps:
        states = euler_cromer(dt=dt)
        if dt == steps[0]:
            t, x, y, vx, vy, r = trajectory_arrays(states)
            write_trajectory(zip(t, x, y, vx, vy, r))
            plot_orbit(x, y)
            animate_orbit(t, x, y, live=live)
        runs.append({"dt_year": dt, **orbit_diagnostics(states)})
    record = {
        "lab": 6, "topic": "Planetary motion", "status": "circular_earth_example",
        "parameters": {"GM_AU3_per_year2": GM, "duration_year": 1.0,
                       "initial_state": {"x_AU": 1.0, "y_AU": 0.0,
                                         "vx_AU_per_year": 0.0, "vy_AU_per_year": 2*pi}},
        "runs": runs,
    }
    write_results(record)
    write_verification(record)
    write_code_appendix()
    print("Earth-Sun example complete; see figures/earth_orbit.gif, earth_orbit.csv, and results.md.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Earth-Sun Euler-Cromer model")
    parser.add_argument("--batch", action="store_true",
                        help="Save plots and animation without opening a window")
    args = parser.parse_args()
    main(live=not args.batch)
