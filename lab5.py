"""PHYS 215 Lab 5. Run python lab5.py, then quarto render lab5.qmd --to pdf.
Requires numpy and matplotlib. No FFT or numerical quadrature library is used.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
FIG = BASE / 'figures'
G_OVER_L, Q, DRIVE, DT = 9.8, 0.5, 2/3, 0.04
FORCES = (0., 0.5, 1.2)

def pendulum(force, theta0=0.2, dt=DT, end=400., stiffness=G_OVER_L):
    """Euler-Cromer; unwrapped angle avoids artificial spectral jumps."""
    t = np.arange(round(end/dt)+1)*dt
    theta, omega = np.zeros_like(t), np.zeros_like(t)
    theta[0] = theta0
    for n in range(len(t)-1):
        acceleration = (-stiffness*np.sin(theta[n])-Q*omega[n]
                        + force*np.sin(DRIVE*t[n]))
        omega[n+1] = omega[n]+dt*acceleration
        theta[n+1] = theta[n]+dt*omega[n+1]
    return t, theta, omega

def trapezoid(t, y):
    """Explicit adjacent trapezoids, including both endpoint half weights."""
    return np.sum((t[1:]-t[:-1])*(y[1:]+y[:-1])/2)

def transform(t, y, max_order):
    """Finite-interval real Fourier coefficients; c0 is the mean, not a0."""
    t, y = np.asarray(t), np.asarray(y)
    if len(t) != len(y) or np.any(np.diff(t) <= 0):
        raise ValueError('Need equal length arrays and increasing times')
    tau = t-t[0]
    duration = tau[-1]
    f = np.arange(1, max_order+1)/duration
    a, b = np.zeros(max_order), np.zeros(max_order)
    for k, frequency in enumerate(f):
        phase = 2*np.pi*frequency*tau
        a[k] = 2*trapezoid(tau, y*np.cos(phase))/duration
        b[k] = 2*trapezoid(tau, y*np.sin(phase))/duration
    return trapezoid(tau, y)/duration, f, a, b

def reconstruct(tau, mean, f, a, b):
    result = np.full_like(tau, mean)
    for frequency, aj, bj in zip(f, a, b):
        result += aj*np.cos(2*np.pi*frequency*tau)+bj*np.sin(2*np.pi*frequency*tau)
    return result

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / (name+'.png'), dpi=180)
    plt.close(fig)

def main():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.grid': True,
                         'grid.alpha': .25, 'lines.linewidth': 1.2})
    metrics = {'pendulum_means_rad': {}}
    # Two analytic tests check DC, normalization, phase, and reconstruction.
    t = np.linspace(0, 1, 2001)
    y = 1+2*np.sin(2*np.pi*t)+.5*np.cos(6*np.pi*t)
    mean, f, a, b = transform(t, y, 10)
    _, _, sa, sb = transform(t, np.sin(2*np.pi*t), 10)
    assert abs(sb[0]-1) < 1e-12 and np.max(abs(sa)) < 1e-12
    assert abs(mean-1) < 1e-12 and abs(b[0]-2) < 1e-12
    assert abs(a[2]-.5) < 1e-12
    error = np.max(abs(reconstruct(t, mean, f, a, b)-y))
    assert error < 1e-11
    metrics['periodic_max_error'] = float(error)
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    ax[0].plot(t, y, label='Signal'); ax[0].plot(t[::40], reconstruct(t, mean, f, a, b)[::40], '.', label='Rebuilt')
    ax[0].set(xlabel='Time (s)', ylabel='y'); ax[0].legend()
    ax[1].stem(f-.08, a, linefmt='C0-', markerfmt='C0o', label='a'); ax[1].stem(f+.08, b, linefmt='C1-', markerfmt='C1s', label='b')
    ax[1].legend(); ax[1].set(xlabel='Frequency (Hz)', ylabel='Coefficient')
    ax[2].stem(f, a*a+b*b); ax[2].set(xlabel='Frequency (Hz)', ylabel='P = a² + b²')
    save(fig, 'test')
    fig, ax = plt.subplots(3, 2, figsize=(9, 8))
    spectra, sensitivity, checks = [], [], []
    for row, force in enumerate(FORCES):
        t, theta, omega = pendulum(force)
        ax[row, 0].plot(t, theta); ax[row, 0].set(xlim=(0, 60), ylabel=f'F = {force:g}\nAngle (rad)')
        ax[row, 1].plot(theta[t<60], omega[t<60]); ax[row, 1].set(xlabel='Angle (rad)', ylabel='Angular velocity (rad/s)')
        _, other, other_w = pendulum(force, theta0=.2+1e-6)
        distance = np.sqrt((other-theta)**2+((other_w-omega)/np.sqrt(G_OVER_L))**2)
        # Fixed early-time interval, well above floating-point saturation.
        mask = (t>=2)&(t<=40)&(distance>1e-13)
        slope = np.polyfit(t[mask], np.log(distance[mask]), 1)[0]
        sensitivity.append((t, distance, slope))
        # Same late window for every run; do not stretch time to a drive period.
        mask = t>=200
        mean, f, a, b = transform(t[mask], theta[mask], 400)
        metrics['pendulum_means_rad'][str(force)] = float(mean)
        power = a*a+b*b
        spectra.append((f, a, b, power))
        peak = np.argmax(power)
        _, fine, _ = pendulum(force, dt=.02)
        _, finer, _ = pendulum(force, dt=.01)
        e1 = np.sqrt(np.mean((theta-fine[::2])**2))
        e2 = np.sqrt(np.mean((fine-finer[::2])**2))
        checks.append([force, slope, f[peak], float(power[peak]), e1, e2])
        np.savetxt(BASE/f'coefficients_F{force:g}.csv', np.column_stack((f,a,b,power)), delimiter=',', header='frequency_Hz,a_rad,b_rad,power_rad2', comments='')
    ax[-1, 0].set_xlabel('Time (s)'); save(fig, 'motion')
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for force, (t, distance, slope) in zip(FORCES, sensitivity):
        ax[0].semilogy(t, np.maximum(distance, 1e-17), label=f'F={force:g}')
        mask=(t>=2)&(t<=40)
        ax[1].plot(t[mask], np.log(np.maximum(distance[mask],1e-17)), label=f'F={force:g}, slope={slope:.3f}/s')
    ax[0].set(xlim=(0,160), xlabel='Time (s)', ylabel='Scaled phase-space separation (rad)')
    ax[1].set(xlabel='Time (s)', ylabel='ln separation'); ax[0].legend(); ax[1].legend(fontsize=8)
    save(fig, 'sensitivity')
    fig, ax = plt.subplots(3, 2, figsize=(9, 7.5))
    for row, (force, (f,a,b,power)) in enumerate(zip(FORCES,spectra)):
        ax[row,0].plot(f,a,label='a'); ax[row,0].plot(f,b,label='b'); ax[row,0].legend()
        ax[row,0].set(ylabel=f'F={force:g}\nCoefficient (rad)', xlim=(0,1))
        ax[row,1].semilogy(f,np.maximum(power,1e-100)); ax[row,1].axvline(DRIVE/(2*np.pi),color='k',ls=':',label='Drive')
        ax[row,1].set(xlim=(0,1),ylabel='P (rad²)'); ax[row,1].legend()
    for axis in ax[-1]: axis.set_xlabel('Frequency (Hz)')
    save(fig,'spectra')
    # Exact alias pair at fs=25 Hz: cos(2pi*20t)=cos(2pi*5t).
    ts=np.arange(26)/25
    alias_error=np.max(abs(np.cos(2*np.pi*20*ts)-np.cos(2*np.pi*5*ts)))
    assert alias_error<1e-12
    metrics['alias_max_error']=float(alias_error)
    # Square-wave values at jumps equal the midpoint of the two limits.
    t=np.linspace(0,1,4001); y=np.sign(np.sin(2*np.pi*t))
    y[np.isclose(t,0)|np.isclose(t,.5)|np.isclose(t,1)]=0
    mean,f,a,b=transform(t,y,50)
    fig,ax=plt.subplots(1,3,figsize=(10,2.8))
    square_errors=[]
    for axis, order in zip(ax,(10,30,50)):
        restored=reconstruct(t,mean,f[:order],a[:order],b[:order])
        axis.plot(t,y,color='0.6',label='Square wave'); axis.plot(t,restored,label=f'K={order}')
        axis.set(xlabel='Time (s)',ylabel='Amplitude',ylim=(-1.4,1.4)); axis.legend(fontsize=8)
        square_errors.append(float(np.sqrt(np.mean((restored-y)**2))))
    save(fig,'square')
    metrics['square_rms_errors']=square_errors
    metrics['runs']=checks
    assert all(row[1]<0 for row in checks)
    assert all(row[5]<row[4] for row in checks)
    (BASE/'verification.json').write_text(json.dumps(metrics,indent=2))
    rows='\n'.join(f'| {r[0]:g} | {r[1]:.4f} | {r[2]:.3f} | {r[3]:.3e} | {r[4]:.3e} | {r[5]:.3e} |' for r in checks)
    means = ', '.join(f'F={force}: {value:.6e}' for force,value in metrics['pendulum_means_rad'].items())
    (BASE/'results.md').write_text('| $F_D$ | Early slope (s$^{-1}$) | Peak (Hz) | Peak $P$ (rad$^2$) | RMS .04 vs .02 | RMS .02 vs .01 |\n|---:|---:|---:|---:|---:|---:|\n'+rows+'\n\nFinite-window means c0 (rad): '+means+'.\n\nPeriodic reconstruction maximum error: '+f'{error:.2e}. Square-wave RMS errors for K=10,30,50: '+', '.join(f'{v:.4f}' for v in square_errors)+'.\n')
    source=Path(__file__).read_text()
    (BASE/'code.md').write_text('```python\n'+source+'\n```\n')
    print(json.dumps(metrics,indent=2))

if __name__ == '__main__':
    main()
