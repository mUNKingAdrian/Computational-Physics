# Computational physics in Python

**Adrian King · University of Illinois Chicago · PHYS 215**

How can you tell whether a numerical model is giving a meaningful answer? These nine studies use different checks, from comparing two independent models of diffusion to testing a simulation against a known physical law.

## Lab files

| Study | Report | Python | Quarto |
| --- | --- | --- | --- |
| 1 · Free fall with linear drag | [PDF](lab1.pdf) | In Quarto | [lab1.qmd](lab1.qmd) |
| 2 · Projectile motion | [PDF](lab2.pdf) | [projectile.py](projectile.py) | [projectile.qmd](projectile.qmd) |
| 3 · Baseball, wind and regression | [PDF](lab3.pdf) | In Quarto | [lab3.qmd](lab3.qmd) · [Figures](lab3_figures.zip) |
| 4 · Oscillations and resonance | [PDF with code](lab4.pdf) | In report | — |
| 5 · Physical pendulum and Fourier analysis | [PDF](lab5.pdf) | [lab5.py](lab5.py) | [lab5.qmd](lab5.qmd) |
| 6 · Planetary motion | [PDF](Lab6_Planetary_Motion.pdf) | [lab6.py](lab6.py) | [lab6.qmd](lab6.qmd) |
| 7 · Electric potential and fields | [PDF](lab7.pdf) | [lab7.py](lab7.py) | [lab7.qmd](lab7.qmd) |
| 8 · Magnetic fields | [PDF](lab8.pdf) | [Solver](biot_savart.py) · [Tests](test_biot_savart.py) · [Report builder](build_lab8_report.py) | — |
| 9 · Diffusion by random walk | [PDF](lab9.pdf) | [lab9.py](lab9.py) | [lab9.qmd](lab9.qmd) |

## Reproducing the calculations

Use **a separate working directory for each lab**. Several scripts write files with the same names, including `results.md` and `code.md`. Keep the script and Quarto source for each study together. For PDF output, install Quarto and LaTeX and run the Python step before rendering.

| Lab | Preparation or calculation | Render |
| --- | --- | --- |
| 1 | Python 3 Jupyter kernel with NumPy and IPython | `quarto render lab1.qmd --to pdf` |
| 2 | `python projectile.py --backend pillow --extra-credit` | `quarto render projectile.qmd --to pdf` |
| 3 | Extract [the four charts recovered from the PDF](lab3_figures.zip) beside the source, keeping the figures directory. | `quarto render lab3.qmd --to pdf` |
| 5 | `python lab5.py` | `quarto render lab5.qmd --to pdf` |
| 6 | `python lab6.py --batch` | `quarto render lab6.qmd --to pdf` |
| 7 | `python lab7.py --batch --backend auto` | `quarto render lab7.qmd --to pdf` |
| 9 | `python lab9.py` | `quarto render lab9.qmd --to pdf` |

The numerical scripts above use NumPy. Lab 2 supports Pillow or PyROOT, Lab 5 uses Matplotlib, and Labs 6 and 9 use CERN ROOT through PyROOT. Lab 7 uses Numba with ROOT or Matplotlib. The Lab 6 Quarto draft contains an unfinished conclusion.

### Lab 8 reconstruction

The solver and report builder were reconstructed from the two listings in the PDF appendix. The standalone solver uses the same vector cross product for all observation points and no longer calls the missing plotting helper. It requires Python 3.9 or later and the standard library.

```bash
python biot_savart.py --geometry loop
python biot_savart.py --geometry straight
python -m unittest -v test_biot_savart
```

All six numerical tests passed, including comparisons with the rounded values on page 9, analytical fields, current reversal and a rotation of the wire. The optional report builder requires NumPy and PyROOT. It passed a syntax check but its ROOT plots have not been regenerated here. The original Lab 8 Quarto source is unavailable.

## From free fall to frequency spectra · Labs 1–5

**Free fall and projectiles.** Lab 1 compares Euler integration with an analytical solution for linear drag. Lab 2 uses motion in a vacuum as a reference before adding quadratic drag and changing air density. These comparisons help separate numerical error from changes in the physical assumptions.

**Baseball and regression.** Lab 3 varies wind and launch conditions, then fits polynomials to simulated ranges. The fitted curves summarize the simulation. Assessing how well they predict real baseball trajectories would require measured flights.

**Oscillation and resonance.** Lab 4 compares Euler, Euler–Cromer and Runge–Kutta methods for oscillatory motion. Lab 5 examines a driven pendulum in the time and frequency domains. A test signal with known Fourier coefficients provides a check before interpreting the pendulum spectrum.

## Diffusion by random walk · Lab 9

Imagine a drop of cream spreading through coffee. One model tracks a concentration profile on a grid. A second model follows many individual walkers and counts where they end up.

I compared the profiles at matched times, then checked the mean and variance. A symmetric distribution can still spread at the wrong rate. For one-dimensional diffusion, the variance should grow as **2Dt**, where *D* is the diffusion coefficient and *t* is elapsed time.

**Research connection** — A simulation can match an average while missing the distribution of outcomes. That distinction matters when evaluating risk.

## Electric potential and fields · Lab 7

I used Python, NumPy and Numba to solve Poisson’s equation on a grid with Gauss–Seidel iteration and successive over-relaxation. I tracked both the largest update and how closely the grid satisfied the equation.

The parallel-plate geometry provides a known solution. A second check compares a symmetry-reduced calculation with the full grid. Near sharp corners, the maximum field depends on grid spacing, so the location of a peak and its exact magnitude need separate interpretation.

## Magnetic fields from currents · Lab 8

I used Simpson’s rule to integrate the Biot–Savart law for a straight wire and a circular loop. For the loop, I compared the numerical field along its axis with the analytical expression and varied the integration step size.

**What this separates** — Shortening the step changes the numerical approximation. Lengthening the wire changes the physical model. The two tests answer different questions.

## Planetary motion · Lab 6

I modeled an orbit around a fixed Sun with the Euler–Cromer method. Equal areas swept in equal times provide a check on angular momentum. A calculation can pass that check while drifting in orbital phase, so the period and trajectory also need independent checks.

## Related projects

[Gold price direction](https://github.com/mUNKingAdrian/Gold_Ensemble_Model) explores forecasting. [Bank marketing](https://github.com/mUNKingAdrian/Bank_Marketing) examines which information is available at decision time.
