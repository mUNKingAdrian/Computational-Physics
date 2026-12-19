"""PHYS 215 Lab 7: electric potential and fields.

Run: python lab7.py --batch --backend auto
ROOT is preferred; Matplotlib is an explicitly reported portable fallback.
Coordinates are in a chosen length unit; q/epsilon_0 = 1 for charge models.
"""
from pathlib import Path
import argparse
import csv
import importlib.util
import json
from time import perf_counter
import numpy as np
from numba import njit

BASE = Path(__file__).resolve().parent
FIGURES = BASE / 'figures'
DATA = BASE / 'data'


@njit(cache=True)
def relax2(v, fixed, source, h, omega=1.0, tol=1e-9,
           max_sweeps=100000, reflect_x=False, reflect_y=False,
           open_y=False):
    """In-place lexicographic GS/SOR, source = rho/epsilon_0.

    Reflection uses centered ghost nodes, V[-1]=V[1]. open_y reflects
    both y edges. All Dirichlet/conductor nodes are masked in fixed.
    Stops on both maximum update and maximum unrelaxed stencil defect.
    """
    nx, ny = v.shape
    history = np.empty((max_sweeps, 3))
    for sweep in range(max_sweeps):
        change = 0.0
        for i in range(nx):
            for j in range(ny):
                if fixed[i, j]:
                    continue
                im = 1 if i == 0 and reflect_x else i-1
                ip = i+1
                jm = 1 if j == 0 and (reflect_y or open_y) else j-1
                jp = ny-2 if j == ny-1 and open_y else j+1
                target = (v[im,j]+v[ip,j]+v[i,jm]+v[i,jp]
                          + h*h*source[i,j])/4
                delta = omega*(target-v[i,j])
                v[i,j] += delta
                change = max(change, abs(delta))
        defect = 0.0
        for i in range(nx):
            for j in range(ny):
                if fixed[i,j]:
                    continue
                im = 1 if i == 0 and reflect_x else i-1
                jm = 1 if j == 0 and (reflect_y or open_y) else j-1
                jp = ny-2 if j == ny-1 and open_y else j+1
                target = (v[im,j]+v[i+1,j]+v[i,jm]+v[i,jp]
                          + h*h*source[i,j])/4
                defect = max(defect, abs(target-v[i,j]))
        history[sweep,0] = sweep+1
        history[sweep,1] = change
        history[sweep,2] = defect
        if sweep >= 9 and max(change, defect) < tol:
            return v, history[:sweep+1].copy()
    raise RuntimeError('2D solver did not converge; increase max_sweeps')


@njit(cache=True)
def relax3(v, source, h, omega=1.85, tol=1e-9, max_sweeps=100000):
    """Six-neighbor GS/SOR with grounded cubic faces and cell source."""
    n = v.shape[0]
    history = np.empty((max_sweeps,3))
    for sweep in range(max_sweeps):
        change = 0.0
        for i in range(1,n-1):
            for j in range(1,n-1):
                for k in range(1,n-1):
                    target = (v[i-1,j,k]+v[i+1,j,k]+v[i,j-1,k]
                              +v[i,j+1,k]+v[i,j,k-1]+v[i,j,k+1]
                              +h*h*source[i,j,k])/6
                    delta = omega*(target-v[i,j,k])
                    v[i,j,k] += delta
                    change = max(change,abs(delta))
        defect = 0.0
        for i in range(1,n-1):
            for j in range(1,n-1):
                for k in range(1,n-1):
                    target = (v[i-1,j,k]+v[i+1,j,k]+v[i,j-1,k]
                              +v[i,j+1,k]+v[i,j,k-1]+v[i,j,k+1]
                              +h*h*source[i,j,k])/6
                    defect = max(defect,abs(target-v[i,j,k]))
        history[sweep,0] = sweep+1
        history[sweep,1] = change
        history[sweep,2] = defect
        if sweep >= 9 and max(change,defect) < tol:
            return v,history[:sweep+1].copy()
    raise RuntimeError('3D solver did not converge')


def boundaries(n):
    mask = np.zeros((n,n),dtype=np.bool_)
    mask[[0,-1],:] = True
    mask[:,[0,-1]] = True
    return mask


def solve2(v, mask, source, h, omega=1.8, **kwargs):
    start = perf_counter()
    answer, hist = relax2(v.copy(),mask,source,h,omega,**kwargs)
    return answer,hist,perf_counter()-start


def field(v,h):
    return tuple(-g for g in np.gradient(v,h,edge_order=2))


def save_grid(name,x,v,ex,ey):
    # x-major storage; plots explicitly transpose to display Cartesian axes.
    xx,yy = np.meshgrid(x,x,indexing='ij')
    np.savetxt(DATA/(name+'.csv'),np.column_stack(
        [xx.ravel(),yy.ravel(),v.ravel(),ex.ravel(),ey.ravel()]),
        delimiter=',',header='x,y,V,Ex,Ey',comments='')


class Plotter:
    def __init__(self,backend):
        self.backend = backend
        self.serial = 0
        if backend == 'root':
            import ROOT
            self.root = ROOT
            ROOT.gROOT.SetBatch(True)
            ROOT.gStyle.SetOptStat(0)
        else:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            self.plt = plt

    def maps(self,name,x,v,ex,ey,title,conductor=None):
        """Potential and normalized direction arrows; magnitude in separate map."""
        step = max(1,len(x)//16)
        if self.backend == 'root':
            R = self.root
            self.serial += 1
            c = R.TCanvas('map'+str(self.serial),title,1200,560)
            c.Divide(2,1)
            keep = []
            h = x[1]-x[0]
            for p,values,label in [(1,v,'V'),(2,np.hypot(ex,ey),'|E|')]:
                c.cd(p)
                R.gPad.SetRightMargin(.17)
                hist = R.TH2D(f'h{self.serial}_{p}',f'{title};x;y;{label}',
                              len(x),x[0]-h/2,x[-1]+h/2,
                              len(x),x[0]-h/2,x[-1]+h/2)
                hist.SetDirectory(0)
                for i in range(len(x)):
                    for j in range(len(x)):
                        value = values[i,j]
                        hist.SetBinContent(i+1,j+1,float(value) if np.isfinite(value) else 0)
                hist.Draw('COLZ')
                keep.append(hist)
                if p == 1:
                    length = (x[-1]-x[0])*.035
                    for i in range(step,len(x)-step,step):
                        for j in range(step,len(x)-step,step):
                            if conductor is not None and conductor[i,j]:
                                continue
                            mag = np.hypot(ex[i,j],ey[i,j])
                            if mag > 1e-10:
                                a = R.TArrow(float(x[i]),float(x[j]),
                                    float(x[i]+length*ex[i,j]/mag),
                                    float(x[j]+length*ey[i,j]/mag),.008,'|>')
                                a.Draw()
                                keep.append(a)
            c.SaveAs(str(FIGURES/(name+'.png')))
            c.Close()
        else:
            plt = self.plt
            fig,ax = plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
            for a,values,label in [(ax[0],v,'Potential V'),(ax[1],np.hypot(ex,ey),'Field magnitude')]:
                shown = np.ma.masked_where(conductor,values) if conductor is not None else values
                limits = {}
                if label=='Field magnitude' and name=='plates':
                    limits = {'vmin':0, 'vmax':1.1}
                im = a.pcolormesh(x,x,shown.T,shading='nearest',cmap='viridis',**limits)
                fig.colorbar(im,ax=a,label=label)
                a.set(xlabel='x (length units)',ylabel='y (length units)',aspect='equal')
            xs = x[::step]
            a,b = ex[::step,::step].copy(),ey[::step,::step].copy()
            mag = np.hypot(a,b)
            a /= np.maximum(mag,1e-30)
            b /= np.maximum(mag,1e-30)
            if conductor is not None:
                a[conductor[::step,::step]]=np.nan
                b[conductor[::step,::step]]=np.nan
            ax[0].quiver(xs,xs,a.T,b.T,color='white',scale=26,width=.004)
            fig.suptitle(title+' (arrows show direction)')
            fig.savefig(FIGURES/(name+'.png'),dpi=160)
            plt.close(fig)

    def curves(self,name,series,xlabel,ylabel,title,logy=False):
        if self.backend == 'root':
            R = self.root
            self.serial += 1
            c=R.TCanvas('curve'+str(self.serial),title,900,600)
            if logy:
                c.SetLogy()
            mg=R.TMultiGraph()
            mg.SetTitle(f'{title};{xlabel};{ylabel}')
            leg=R.TLegend(.53,.7,.88,.89)
            leg.SetBorderSize(0)
            keep=[]
            for k,(x,y,label) in enumerate(series):
                g=R.TGraph(len(x),np.ascontiguousarray(x,dtype='float64'),
                           np.ascontiguousarray(y,dtype='float64'))
                g.SetLineColor([R.kBlue+1,R.kRed+1,R.kGreen+2,R.kMagenta+1][k%4])
                g.SetLineWidth(2)
                mg.Add(g,'L')
                leg.AddEntry(g,label,'l')
                keep.append(g)
            mg.Draw('A')
            leg.Draw()
            c.SaveAs(str(FIGURES/(name+'.png')))
            c.Close()
        else:
            plt=self.plt
            fig,ax=plt.subplots(figsize=(7,4.2),layout='constrained')
            for x,y,label in series:
                ax.plot(x,y,label=label)
            ax.set(xlabel=xlabel,ylabel=ylabel,title=title)
            if logy:
                ax.set_yscale('log')
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
            fig.savefig(FIGURES/(name+'.png'),dpi=160)
            plt.close(fig)


def metric(hist,seconds):
    return dict(sweeps=int(hist[-1,0]),max_update=float(hist[-1,1]),
                stencil_defect=float(hist[-1,2]),seconds=float(seconds))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',action='store_true',help='Accepted for lab consistency; all figures are saved.')
    parser.add_argument('--backend',choices=['auto','root','matplotlib'],default='auto')
    args=parser.parse_args()
    backend=args.backend
    if backend=='auto':
        backend='root' if importlib.util.find_spec('ROOT') else 'matplotlib'
    for folder in [FIGURES,DATA,BASE/'report',BASE/'output',BASE/'references']:
        folder.mkdir(parents=True,exist_ok=True)
    plots=Plotter(backend)
    # Compile before timing comparisons; these are iteration counts, not benchmarks.
    tiny=np.zeros((5,5)); mask=boundaries(5)
    relax2(tiny,mask,tiny.copy(),.5,max_sweeps=20)
    relax3(np.zeros((5,5,5)),np.zeros((5,5,5)),.5,max_sweeps=20)
    results={'backend':backend,'tolerance':1e-9,'length_unit':'chosen, consistent',
             'source_normalization':'q/epsilon_0 = 1 (3D); lambda/epsilon_0 = 1 (2D)'}

    # Problem 1: vertical electrodes, insulating horizontal edges.
    n=81; x=np.linspace(-1,1,n); h=x[1]-x[0]
    v=np.zeros((n,n)); fixed=np.zeros_like(v,dtype=bool)
    v[0,:]=-1; v[-1,:]=1; fixed[[0,-1],:]=True
    src=np.zeros_like(v)
    gs,hgs,tgs=solve2(v,fixed,src,h,omega=1,open_y=True)
    sor,hsor,tsor=solve2(v,fixed,src,h,omega=1.85,open_y=True)
    ex,ey=field(sor,h)
    exact=np.broadcast_to(x[:,None],v.shape)
    error=float(np.max(np.abs(sor-exact)))
    results['plates']={'GS':metric(hgs,tgs),'SOR':metric(hsor,tsor),
        'max_error_V_equals_x':error,'max_difference_GS_SOR':float(np.max(abs(gs-sor))),
        'max_field_error':float(np.max(np.hypot(ex+1,ey)))}
    assert error<1e-5 and np.max(abs(gs-sor))<1e-5
    assert np.array_equal(sor[fixed],v[fixed])
    save_grid('plates',x,sor,ex,ey)
    plots.maps('plates',x,sor,ex,ey,'Parallel plates: -1 V and +1 V')
    plots.curves('convergence',[(hgs[:,0],hgs[:,2],'Gauss-Seidel'),
        (hsor[:,0],hsor[:,2],'SOR, omega=1.85')],'Sweep','Maximum stencil defect (V)',
        'Same grid and stopping criteria',True)

    # Problem 2: square metal bar, half-width .35, inside square [-1,1]^2.
    xx,yy=np.meshgrid(x,x,indexing='ij')
    bar=(abs(xx)<=.35+1e-12)&(abs(yy)<=.35+1e-12)
    fixed=boundaries(n)|bar; v=np.zeros_like(v); v[bar]=1
    full,hfull,tfull=solve2(v,fixed,src,h)
    qx=np.linspace(0,1,41); qxx,qyy=np.meshgrid(qx,qx,indexing='ij')
    qbar=(qxx<=.35+1e-12)&(qyy<=.35+1e-12)
    qfixed=qbar.copy(); qfixed[-1,:]=True; qfixed[:,-1]=True
    qv=np.zeros((41,41)); qv[qbar]=1
    quarter,hquarter,tquarter=solve2(qv,qfixed,np.zeros_like(qv),h,
        reflect_x=True,reflect_y=True)
    idx=np.abs(np.arange(n)-n//2)
    reconstructed=quarter[np.ix_(idx,idx)]
    diff=float(np.max(abs(full-reconstructed)))
    results['bar']={'full':metric(hfull,tfull),'quarter':metric(hquarter,tquarter),
        'max_full_quarter_difference':diff,
        'full_free_nodes':int(np.sum(~fixed)),'quarter_free_nodes':int(np.sum(~qfixed)),
        'max_reflection_error':float(max(np.max(abs(full-full[::-1,:])),np.max(abs(full-full[:,::-1]))))}
    assert diff<1e-5 and full.min()>=-1e-8 and full.max()<=1+1e-8
    assert np.array_equal(full[fixed],v[fixed])
    ex,ey=field(full,h); ex[bar]=0; ey[bar]=0
    save_grid('bar',x,full,ex,ey)
    plots.maps('bar',x,full,ex,ey,'Grounded prism and +1 V square bar',bar)

    # Problem 3A: consistent 2D source. It represents line charge per unit z.
    n2=101; x2=np.linspace(-4,4,n2); h2=x2[1]-x2[0]; c=n2//2
    v2=np.zeros((n2,n2)); s2=np.zeros_like(v2); s2[c,c]=1/h2**2
    v2,hist2,t2=solve2(v2,boundaries(n2),s2,h2,omega=1.9)
    e2x,e2y=field(v2,h2)
    plots.maps('charge2d',x2,v2,e2x,e2y,'2D source: line-charge interpretation')
    save_grid('charge2d',x2,v2,e2x,e2y)
    # Reference subtraction removes the arbitrary 2D potential constant.
    r=x2[c+3:c+26]; ref=c+25; r0=x2[ref]
    dv=v2[c+3:c+26,c]-v2[ref,c]
    log_exact=-np.log(r/r0)/(2*np.pi)
    plots.curves('radial2d',[(r,dv,'2D relaxation, reference subtracted'),
        (r,log_exact,'Infinite line: -ln(r/r0)/(2 pi)')],
        'r (length units)','V(r)-V(r0)','2D comparison along +x; square-wall effects remain')
    results['charge2d']={**metric(hist2,t2),'integrated_source':float(s2.sum()*h2*h2),
                         'source_interpretation':'line charge per unit length'}

    # Problem 3B: genuine 3D point charge, grounded cube, 2D visualization.
    charge_runs=[]
    for label,L,n3 in [('small',2.,41),('large',4.,81),('coarse',4.,41)]:
        axis=np.linspace(-L,L,n3); dh=axis[1]-axis[0]; mid=n3//2
        source=np.zeros((n3,n3,n3)); source[mid,mid,mid]=1/dh**3
        start=perf_counter()
        vol,hist=relax3(np.zeros_like(source),source,dh)
        seconds=perf_counter()-start
        e=field(vol,dh)
        results['charge3d_'+label]={**metric(hist,seconds),'n':n3,'half_box_size':L,
            'h':float(dh),'integrated_source':float(source.sum()*dh**3)}
        assert abs(source.sum()*dh**3-1)<1e-12
        assert np.max(abs(vol[0]))==0 and vol.min()>=-1e-8
        radii=axis[mid+1:-1]
        numerical=vol[mid+1:-1,mid,mid]
        enum=e[0][mid+1:-1,mid,mid]
        analytic=1/(4*np.pi*radii)
        eanalytic=1/(4*np.pi*radii**2)
        np.savetxt(DATA/('radial3d_'+label+'.csv'),
            np.column_stack([radii,numerical,analytic,enum,eanalytic]),delimiter=',',
            header='r,V_numerical,V_Coulomb,Er_numerical,Er_Coulomb',comments='')
        sample=int(np.argmin(abs(radii-1)))
        results['charge3d_'+label]['relative_V_error_at_r1']=float(abs(numerical[sample]/analytic[sample]-1))
        results['charge3d_'+label]['relative_E_error_at_r1']=float(abs(enum[sample]/eanalytic[sample]-1))
        charge_runs.append((radii,numerical,enum,label))
        if label=='large':
            plots.maps('charge3d',axis,vol[:,:,mid],e[0][:,:,mid],e[1][:,:,mid],
                       '3D point charge: central z=0 slice')
            save_grid('charge3d_slice',axis,vol[:,:,mid],e[0][:,:,mid],e[1][:,:,mid])
    rline=np.linspace(.3,1.8,200)
    series=[(r,v,'Cube '+label) for r,v,ef,label in charge_runs[:2]]
    plots.curves('radial3d',series+[(rline,1/(4*np.pi*rline),'Free-space Coulomb')],
        'r (length units)','Potential V','3D potential: box boundary effect')
    series=[(r,ef,'Cube '+label) for r,v,ef,label in charge_runs[:2]]
    plots.curves('field3d',series+[(rline,1/(4*np.pi*rline**2),'Free-space Coulomb')],
        'r (length units)','Radial electric field','3D electric field along +x',True)
    # Same physical box and sample radii; finite grounded-box error does not
    # disappear through refinement. Compare local field and potential changes.
    fine,coarse=charge_runs[1],charge_runs[2]
    common=np.arange(.4,1.81,.2)
    fine_v=np.interp(common,fine[0],fine[1]); coarse_v=np.interp(common,coarse[0],coarse[1])
    results['refinement']={'r_min':.4,'r_max':1.8,
        'max_V_difference_h02_h01':float(np.max(abs(fine_v-coarse_v)))}
    np.savetxt(DATA/'refinement.csv',np.column_stack([common,coarse_v,fine_v]),
        delimiter=',',header='r,V_h02,V_h01',comments='')
    results['checks']='Passed: plate analytic solution, GS/SOR agreement, fixed potentials, bar symmetry, full/quarter agreement, charge normalization, nonnegative grounded solutions.'
    (BASE/'verification.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    write_results(results)
    code=Path(__file__).read_text(encoding='utf-8')
    # Bound each listing page by estimated wrapped lines. This keeps long
    # comments and strings from colliding with page numbers in the PDF.
    pages=[]
    chunk=[]
    used=0
    for line in code.splitlines():
        weight=max(1,(len(line)+77)//78)
        if used+weight>43 and chunk:
            pages.append('```python\n'+'\n'.join(chunk)+'\n```')
            chunk=[]
            used=0
        chunk.append(line)
        used+=weight
    if chunk:
        if used<=8 and pages:
            pages[-1]=pages[-1][:-3]+'\n'.join(chunk)+'\n```'
        else:
            pages.append('```python\n'+'\n'.join(chunk)+'\n```')
    (BASE/'code.md').write_text('\n\n\\newpage\n\n'.join(pages)+'\n',encoding='utf-8')
    print(json.dumps(results,indent=2))


def write_results(r):
    p=r['plates']; b=r['bar']; s=r['charge3d_small']; l=r['charge3d_large']
    lines=['## Computed results','',
        f"Figures in this report were generated with **{r['backend']}**. The Python program also provides ROOT TH2D, TArrow and TGraph plotting; ROOT was not available in the generation environment." if r['backend']!='root' else 'All figures were generated with ROOT.',
        '', '| Check | Result |','|:--|--:|',
        f"| Plate GS sweeps | {p['GS']['sweeps']} |",
        f"| Plate SOR sweeps | {p['SOR']['sweeps']} |",
        f"| GS/SOR sweep ratio | {p['GS']['sweeps']/p['SOR']['sweeps']:.2f} |",
        f"| Maximum plate potential error vs. V=x | {p['max_error_V_equals_x']:.3g} V |",
        f"| Maximum plate field error vs. (-1,0) | {p['max_field_error']:.3g} |",
        f"| Full/quarter bar potential difference | {b['max_full_quarter_difference']:.3g} V |",
        f"| Full/quarter free nodes | {b['full_free_nodes']} / {b['quarter_free_nodes']} |",
        f"| Full/quarter bar sweeps | {b['full']['sweeps']} / {b['quarter']['sweeps']} |",'',
        'The largest update and the largest difference from the neighbor-based target were each below $10^{-9}$ V. The repeated updates have settled down. Grid spacing and wall distance can still affect the answer.',
        '', '| 3D run | Grid | h | Sweeps | V error at r=1 vs. free space | E error at r=1 |',
        '|:--|--:|--:|--:|--:|--:|']
    for key in ['small','large','coarse']:
        a=r['charge3d_'+key]
        lines.append(f"| {key}, L={a['half_box_size']:g} | {a['n']} cubed | {a['h']:.2f} | {a['sweeps']} | {a['relative_V_error_at_r1']:.2%} | {a['relative_E_error_at_r1']:.2%} |")
    lines+=['',f"Keeping h=0.1 and moving the walls from L=2 to L=4 reduces the potential difference from the isolated-charge formula at r=1 from {s['relative_V_error_at_r1']:.2%} to {l['relative_V_error_at_r1']:.2%}. A difference remains because the grounded walls still affect the potential.",
        '',f"Keeping the walls at L=4 and reducing h from 0.2 to 0.1 changes the potential by at most {r['refinement']['max_V_difference_h02_h01']:.3g} V at r=0.4,0.6,...,1.8. This checks sensitivity to grid spacing. More grid sizes would be needed to establish how quickly the error decreases.",
        '',r['checks'],'']
    (BASE/'results.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    main()
