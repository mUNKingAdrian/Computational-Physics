# Computational physics in Python

**Adrian King · University of Illinois Chicago · PHYS 215**

How can you tell whether a numerical model is giving a meaningful answer? These four studies use different checks, from comparing two independent models of diffusion to testing a simulation against a known physical law.

This portfolio summarizes the methods and checks. Course handouts, full solutions and source files are excluded.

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
