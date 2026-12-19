"""Lab 2: textbook forward Euler model. Run with --backend root for ROOT plots.

The optional pillow backend produces portable preview figures without PyROOT.
All physical calculations are identical for both plotting backends.
"""
from pathlib import Path
import argparse
import csv
import json
import math
import numpy as np

G = 9.8
V0 = 700.0
K = 4e-5  # B2/m, in inverse metres (already divided by mass)
DT = 0.02
T0 = 300.0  # K; chosen sea-level temperature for optional extra credit
LAPSE = 6.5e-3
ALPHA = 2.5
ANGLES = (30, 35, 40, 45, 50, 55)


# Physical parameters and initial conditions (SI units)
params = {"g": G, "k": K, "T0": T0, "lapse": LAPSE, "alpha": ALPHA}
initial_position = np.array([0.0, 0.0], dtype=np.float64)
initial_velocity = V0
dt = DT
t_max = 300.0


def density_ratio(y, params=params):
    base = 1.0 - params["lapse"] * max(y, 0.0) / params["T0"]
    if base <= 0:
        raise ValueError("Altitude outside the adiabatic model domain")
    return base ** params["alpha"]


# State-space representation: [x, y, vx, vy]
def derivatives(t, state, params):
    position_x, position_y, velocity_x, velocity_y = state
    g, k = params["g"], params["k"]
    speed = np.hypot(velocity_x, velocity_y)
    if params["model"] == "vacuum":
        k = 0.0
    elif params["model"] == "adiabatic":
        k *= density_ratio(position_y, params)
    dx_dt = velocity_x
    dy_dt = velocity_y
    dvx_dt = -k * speed * velocity_x
    dvy_dt = -g - k * speed * velocity_y
    return np.array([dx_dt, dy_dt, dvx_dt, dvy_dt], dtype=np.float64)


# Analytical solution without air resistance
# Quadratic drag is evaluated numerically, not with the linear-drag solution.
def analytical_range(angle):
    theta = np.radians(angle)
    return initial_velocity**2 * np.sin(2 * theta) / params["g"]


def analytical_height(angle):
    theta = np.radians(angle)
    return initial_velocity**2 * np.sin(theta)**2 / (2 * params["g"])


def exact(angle):
    return analytical_range(angle), analytical_height(angle)


# Euler integration: all components use the old state

def euler_step(t, state, dt, params):
    return state + dt * derivatives(t, state, params)


def simulate(angle, model="vacuum", dt=DT, step=euler_step):
    """Return (t, x, y, vx, vy) samples, range, and maximum sampled height."""
    if not np.isfinite(angle) or not 0 <= angle <= 90:
        raise ValueError("Require 0 <= angle <= 90")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Require a finite positive time step")
    if model not in ("vacuum", "drag", "adiabatic"):
        raise ValueError("Unknown physical model")
    theta = np.radians(angle)
    initial_state = np.array([
        *initial_position,
        initial_velocity * np.cos(theta),
        initial_velocity * np.sin(theta)], dtype=np.float64)
    run_params = {**params, "model": model}
    time = [0.0]
    state = [initial_state]
    if angle == 0:
        return np.column_stack((time, state)), 0.0, 0.0
    height = 0.0
    for i in range(1, math.ceil(t_max / dt) + 1):
        next_state = step(time[-1], state[-1], dt, run_params)
        height = max(height, next_state[1])
        # Ground impact: retain the original interpolation to y = 0.
        if next_state[1] < 0:
            fraction = state[-1][1] / (state[-1][1] - next_state[1])
            impact_state = state[-1] + fraction * (next_state - state[-1])
            impact_state[1] = 0.0
            time.append(time[-1] + fraction * dt)
            state.append(impact_state)
            points = np.column_stack((time, state))
            return points, points[-1, 1], height
        time.append(time[-1] + dt)
        state.append(next_state)
    raise RuntimeError("Projectile did not land before 300 seconds")


COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#555555']


def plot(out, name, title, xlabel, ylabel, series, limits, backend):
    """Series contain label, x samples, y samples. Distances plotted in km."""
    xmax, ymax = limits
    if backend == 'root':
        import ROOT
        ROOT.gROOT.SetBatch(True)
        ROOT.gStyle.SetOptStat(0)
        canvas = ROOT.TCanvas(name, title, 1100, 720)
        canvas.SetLeftMargin(.12)
        canvas.SetBottomMargin(.12)
        canvas.SetGrid()
        frame = canvas.DrawFrame(0, 0, xmax, ymax)
        frame.SetTitle(f'{title};{xlabel};{ylabel}')
        legend = ROOT.TLegend(.66, .65, .89, .88)
        legend.SetBorderSize(0)
        legend.SetFillStyle(0)
        keep = [frame, legend]
        for i, (label, xs, ys) in enumerate(series):
            xs = np.ascontiguousarray(xs, dtype=np.float64)
            ys = np.ascontiguousarray(ys, dtype=np.float64)
            graph = ROOT.TGraph(len(xs), xs, ys)
            graph.SetLineColor(ROOT.TColor.GetColor(COLORS[i % len(COLORS)]))
            graph.SetLineWidth(2)
            graph.Draw('L SAME')
            legend.AddEntry(graph, label, 'l')
            keep.extend([xs, ys, graph])
        legend.Draw()
        canvas.SaveAs(str(out / f'{name}.png'))
        canvas.SaveAs(str(out / f'{name}.pdf'))
        canvas.Close()
        return
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new('RGB', (1650, 1080), 'white')
    draw = ImageDraw.Draw(image)
    fontpath = Path('C:/Windows/Fonts/arial.ttf')
    font = ImageFont.truetype(str(fontpath), 26) if fontpath.exists() else ImageFont.load_default()
    big = ImageFont.truetype(str(fontpath), 34) if fontpath.exists() else font
    left, top, right, bottom = 145, 100, 1570, 950
    def coord(x, y):
        return left + x / xmax * (right-left), bottom - y / ymax * (bottom-top)
    for i in range(6):
        x = xmax * i / 5
        y = ymax * i / 5
        xx, yy = coord(x, y)
        draw.line((xx, top, xx, bottom), fill='#dddddd', width=2)
        draw.line((left, yy, right, yy), fill='#dddddd', width=2)
        draw.text((xx, bottom+18), f'{x:g}', font=font, fill='black', anchor='mt')
        draw.text((left-18, yy), f'{y:g}', font=font, fill='black', anchor='rm')
    draw.rectangle((left, top, right, bottom), outline='black', width=3)
    draw.text((825, 30), title, font=big, fill='black', anchor='mt')
    draw.text((825, 1020), xlabel, font=font, fill='black', anchor='mt')
    draw.text((left, 68), ylabel, font=font, fill='black')
    for i, (label, xs, ys) in enumerate(series):
        color = COLORS[i % len(COLORS)]
        xy = [coord(x, y) for x, y in zip(xs, ys)]
        if len(xy) > 1:
            draw.line(xy, fill=color, width=4)
        ly = 130 + 38*i
        draw.rectangle((1150, ly-3, 1550, ly+30), fill='white')
        draw.line((1160, ly+13, 1210, ly+13), fill=color, width=4)
        draw.text((1225, ly), label, font=font, fill='black')
    image.save(out / f'{name}.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['root', 'pillow'], default='root')
    parser.add_argument('--extra-credit', action='store_true')
    args = parser.parse_args()
    if args.backend == 'root':
        try:
            import ROOT
        except ImportError as exc:
            raise SystemExit('PyROOT is required. Use --backend pillow only for portable previews.') from exc
    base = Path(__file__).resolve().parent
    figures = base / 'figures'
    figures.mkdir(exist_ok=True)
    models = ['vacuum', 'drag'] + (['adiabatic'] if args.extra_credit else [])
    summary = {'backend': args.backend, 'dt_s': DT, 'models': {}, 'convergence': []}
    for model in models:
        label = {'vacuum': 'No air resistance', 'drag': 'Constant-density drag',
                 'adiabatic': 'Adiabatic atmosphere'}[model]
        trajectories = []
        for angle in ANGLES:
            points, _, _ = simulate(angle, model)
            trajectories.append((f'{angle} degrees', [p[1]/1000 for p in points],
                                  [p[2]/1000 for p in points]))
        plot(figures, f'{model}_trajectories', label, 'Horizontal distance (km)',
             'Height (km)', trajectories, (60, 20), args.backend)
        sweep = [(angle, *simulate(angle, model)[1:]) for angle in range(91)]
        for quantity, index, ymax in [('range', 1, 60), ('height', 2, 30)]:
            lines = [('Euler', [s[0] for s in sweep], [s[index]/1000 for s in sweep])]
            if model == 'vacuum':
                lines.append(('Analytical', list(range(91)),
                              [exact(a)[index-1]/1000 for a in range(91)]))
            plot(figures, f'{model}_{quantity}', f'{label}: {quantity} vs launch angle',
                 'Launch angle (degrees)', f'{quantity.capitalize()} (km)', lines,
                 (90, ymax), args.backend)
        optimum = max(sweep, key=lambda row: row[1])
        summary['models'][model] = {'optimal_angle_deg': optimum[0],
                                   'maximum_range_km': optimum[1]/1000,
                                   'height_at_90_km': sweep[-1][2]/1000}
        with (base / f'{model}_angle_sweep.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['angle_deg', 'range_m', 'maximum_height_m'])
            writer.writerows(sweep)
    for dt in (.1, .05, .02, .01):
        _, rv, hv = simulate(45, 'vacuum', dt)
        _, rd, hd = simulate(45, 'drag', dt)
        er, eh = exact(45)
        summary['convergence'].append({'dt_s': dt, 'vacuum_range_error_m': rv-er,
                                       'vacuum_height_error_m': hv-eh,
                                       'drag_range_km': rd/1000, 'drag_height_km': hd/1000})
    with (base / 'results.json').open('w') as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
