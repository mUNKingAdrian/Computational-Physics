"""Reconstructed from the Lab 8 report, section 8.2.

Requires NumPy and CERN PyROOT. Run in a dedicated lab directory to produce
plots, CSV data, Markdown snippets and verification.json. The original
Quarto source is unavailable. See lab8.pdf for the rendered report.
"""
from array import array
from pathlib import Path
import json
import math
import numpy as np
import ROOT
from biot_savart import MU_0, magnetic_field, circular_loop_field, straight_wire_field
BASE = Path(__file__).resolve().parent
FIGURES = BASE / "figures"
DATA = BASE / "data"
RADIUS = 0.1
CURRENT = 1.0
HALF_LENGTH = 0.1


def wire_x_field(point, half_length, current=CURRENT, intervals=1000):
    """Lecture geometry, from (-L,0,0) to (+L,0,0), with current along +x."""
    def wire(u):
        return u, 0.0, 0.0
    def tangent(u):
        return 1.0, 0.0, 0.0
    return magnetic_field(point, current, wire, tangent,
                          -half_length, half_length, intervals)


def finite_wire_exact(z, half_length):
    return MU_0*CURRENT*half_length/(2*math.pi*z*math.hypot(z, half_length))


def loop_axis_exact(z):
    return MU_0*CURRENT*RADIUS**2/(2*(RADIUS**2+z*z)**1.5)


def graph(x, y, color, marker=20):
    item = ROOT.TGraph(len(x), array('d', map(float, x)), array('d', map(float, y)))
    item.SetLineColor(color)
    item.SetLineWidth(2)
    item.SetMarkerColor(color)
    item.SetMarkerStyle(marker)
    item.SetMarkerSize(.7)
    return item


def draw_curves(pad, series, title, xlabel, ylabel, logx=False, logy=False):
    pad.SetLeftMargin(.15)
    pad.SetRightMargin(.05)
    pad.SetBottomMargin(.14)
    pad.SetTopMargin(.09)
    pad.SetGrid()
    pad.SetLogx(logx)
    pad.SetLogy(logy)
    multi = ROOT.TMultiGraph()
    multi.SetTitle(f"{title};{xlabel};{ylabel}")
    legend = ROOT.TLegend(.49,.68,.93,.89)
    legend.SetBorderSize(0)
    legend.SetFillStyle(0)
    legend.SetTextSize(.029)
    keep = [multi, legend]
    colors = (ROOT.kBlue+1, ROOT.kRed+1, ROOT.kGreen+2, ROOT.kMagenta+1, ROOT.kBlack)
    for index, (x, y, label, option) in enumerate(series):
        item = graph(x,y,colors[index % len(colors)],20+index%5)
        multi.Add(item, option)
        legend.AddEntry(item,label,option.lower())
        keep.append(item)
    multi.Draw("A")
    legend.Draw()
    return keep


def field_map(name, loop=False):
    if loop:
        xs = np.linspace(-2*RADIUS,2*RADIUS,41)
        zs = np.linspace(-2*RADIUS,2*RADIUS,41)
        title = "Loop field in the xz plane"
    else:
        xs = np.linspace(-.2,.2,41)
        zs = np.linspace(.01,.2,31)
        title = "Finite wire: current along +x"
    dx, dz = xs[1]-xs[0], zs[1]-zs[0]
    canvas = ROOT.TCanvas(name,name,900,900)
    canvas.SetCanvasSize(900,900)
    canvas.SetLeftMargin(.15)
    canvas.SetRightMargin(.20)
    canvas.SetBottomMargin(.20)
    canvas.SetTopMargin(.15)
    hist = ROOT.TH2D(name+"_map",title+";x (m);z (m);|B| (#muT)",
                     len(xs),xs[0]-dx/2,xs[-1]+dx/2,
                     len(zs),zs[0]-dz/2,zs[-1]+dz/2)
    hist.SetDirectory(0)
    rows, vectors = [], []
    for i,x in enumerate(xs):
        for j,z in enumerate(zs):
            if loop and math.hypot(abs(x)-RADIUS,z)<.08*RADIUS:
                continue
            if loop:
                bx,by,bz = circular_loop_field((float(x),0.,float(z)),RADIUS,CURRENT,1000)
            else:
                bx,by,bz = wire_x_field((float(x),0.,float(z)),HALF_LENGTH)
            magnitude = math.hypot(bx,by,bz)
            hist.SetBinContent(i+1,j+1,magnitude*1e6)
            rows.append((x,z,bx,by,bz,magnitude))
            if loop and i%4==0 and j%4==0 and 0<i<len(xs)-1 and 0<j<len(zs)-1 and magnitude>0:
                vectors.append((x,z,bx/magnitude,bz/magnitude))
    hist.Draw("COLZ")
    hist.GetZaxis().SetTitleOffset(1.0)
    for axis in (hist.GetXaxis(),hist.GetYaxis(),hist.GetZaxis()):
        axis.SetLabelSize(.032)
        axis.SetTitleSize(.035)
    keep = [hist]
    if loop:
        for x,z,bx,bz in vectors:
            arrow = ROOT.TArrow(float(x),float(z),float(x+.012*bx),float(z+.012*bz),.009,"|>")
            arrow.SetLineColor(ROOT.kWhite)
            arrow.SetFillColor(ROOT.kWhite)
            arrow.Draw()
            keep.append(arrow)
        for x,style in ((RADIUS,5),(-RADIUS,24)):
            marker = ROOT.TMarker(x,0.,style)
            marker.SetMarkerColor(ROOT.kMagenta+2)
            marker.SetMarkerSize(1.8)
            marker.Draw()
            keep.append(marker)
    canvas.SaveAs(str(FIGURES/(name+".png")))
    canvas.Close()
    np.savetxt(DATA/(name+".csv"),rows,delimiter=",",
               header="x_m,z_m,Bx_T,By_T,Bz_T,magnitude_T",comments="")
    return rows


def main():
    FIGURES.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    ROOT.gROOT.SetBatch(True)
    ROOT.gStyle.SetOptStat(0)
    ROOT.gStyle.SetTitleFontSize(.035)
    ROOT.gStyle.SetPalette(ROOT.kViridis)
    results = {"radius_m":RADIUS,"current_A":CURRENT,"wire_half_length_m":HALF_LENGTH,
               "mu0_T_m_per_A":MU_0,"integration_rule":"composite Simpson"}
    z = np.linspace(.01,.5,80)
    canvas = ROOT.TCanvas("wire_comparison","Wire comparison",1200,550)
    canvas.Divide(2,1)
    series, numerical_errors = [], []
    for length in (.05,.1,.5,1.):
        n = max(1000,2*math.ceil(length/.0002))
        values = np.array([-wire_x_field((0.,0.,float(zz)),length,intervals=n)[1] for zz in z])
        exact = np.array([finite_wire_exact(zz,length) for zz in z])
        numerical_errors.extend(abs(values/exact-1))
        series.append((z,values*1e6,f"2L = {2*length:g} m","L"))
        np.savetxt(DATA/f"wire_length_{length:g}.csv",np.column_stack((z,values,exact)), delimiter=",",header="z_m,numerical_magnitude_T,finite_wire_exact_T",comments="")
    infinite = MU_0*CURRENT/(2*math.pi*z)
    keep = draw_curves(canvas.cd(1),series+[(z,infinite*1e6,"Infinite wire (Ampere)","L")],
                        "Field on the z axis","z (m)","-B_{y} (#muT)",logy=True)
    ratios = [(z,np.array([length/math.hypot(length,zz) for zz in z]),f"2L = {2*length:g} m","L")
              for length in (.05,.1,.5,1.)]
    keep += draw_curves(canvas.cd(2),ratios,"Finite / infinite field","z (m)","B_{finite} / B_{infinite}")
    canvas.SaveAs(str(FIGURES/"wire_length_comparison.png"))
    canvas.Close()
    results["wire_max_relative_error_vs_finite_exact"] = float(max(numerical_errors))
    results["wire_length_study_at_z005"] = [
        {"half_length_m":l,"ratio_to_infinite":l/math.hypot(l,.05),
         "fractional_shortfall":1-l/math.hypot(l,.05)} for l in (.025,.05,.1,.25,.5,1.)]
    wire_rows = field_map("wire_xz_map")
    loop_rows = field_map("loop_xz_map",loop=True)
    axis_z = np.linspace(-.5,.5,101)
    fields = np.array([circular_loop_field((0.,0.,float(zz)),RADIUS,CURRENT,1000) for zz in axis_z])
    exact = np.array([loop_axis_exact(zz) for zz in axis_z])
    results["loop_max_relative_axis_error"] = float(np.max(abs(fields[:,2]/exact-1)))
    results["loop_max_transverse_axis_field_T"] = float(np.max(np.hypot(fields[:,0],fields[:,1])))
    results["loop_center_Bz_T"] = float(circular_loop_field((0.,0.,0.),RADIUS,CURRENT)[2])
    canvas = ROOT.TCanvas("loop_axis","Loop axis",900,600)
    keep = draw_curves(canvas,[(axis_z,fields[:,2]*1e6,"Simpson, N = 1000","P"),
                               (axis_z,exact*1e6,"Exact axial field","L")],
                        "Circular loop: axial field","z (m)","B_{z} (#muT)")
    canvas.SaveAs(str(FIGURES/"loop_axis_validation.png"))
    canvas.Close()
    np.savetxt(DATA/"loop_axis.csv",np.column_stack((axis_z,fields,exact)),delimiter= ",",
               header="z_m,Bx_T,By_T,Bz_T,exact_Bz_T",comments="")
    ns = (8,16,32,64,128,256,512,1024)
    point = (.08,0.,.02)
    reference = np.array(circular_loop_field(point,RADIUS,CURRENT,8192))
    finer = np.array(circular_loop_field(point,RADIUS,CURRENT,16384))
    results["off_axis_reference_relative_difference"] = float(np.linalg.norm(reference-finer)/np.linalg.norm(finer))
    rows = []
    for n in ns:
        loop = np.array(circular_loop_field((0.,0.,.05),RADIUS,CURRENT,n))
        off = np.array(circular_loop_field(point,RADIUS,CURRENT,n))
        wire = -wire_x_field((0.,0.,.05),HALF_LENGTH,intervals=n)[1]
        rows.append((n,2*math.pi/n,abs(loop[2]/loop_axis_exact(.05)-1),
                     abs(wire/finite_wire_exact(.05,HALF_LENGTH)-1),
                     np.linalg.norm(off-reference)/np.linalg.norm(reference)))
    results["integration_refinement"] = [dict(zip(("N","angle_step_rad","loop_axis_relative_error",
                                                  "wire_relative_error", "loop_off_axis_relative_error"),row))
                                          for row in rows]
    ns_array = np.array(ns,dtype=float)
    canvas = ROOT.TCanvas("integration_steps","Integration precision",1200,550)
    canvas.Divide(2,1)
    keep = draw_curves(canvas.cd(1),[(ns_array,np.maximum(np.array(rows)[:,2],1e-16),"Loop axis","LP"), (ns_array,np.maximum(np.array(rows)[:,3],1e-16),"Finite wire","LP")],
                        "Exact-solution error","Simpson intervals N","Relative error",True,True)
    keep += draw_curves(canvas.cd(2),[(ns_array,np.maximum(np.array(rows)[:,4],1e-16),"Loop off axis vs N=8192","LP")],
                         "Off-axis integration check","Simpson intervals N","Relative vector difference",True,True)
    canvas.SaveAs(str(FIGURES/"integration_refinement.png"))
    canvas.Close()
    np.savetxt(DATA/"integration_refinement.csv",rows,delimiter=",",
               header= "N,angle_step_rad,loop_axis_relative_error,wire_relative_error,loop_off_axis_relative_error",comments="")
    rotated = straight_wire_field(.05,HALF_LENGTH,CURRENT)
    lecture = wire_x_field((0.,0.,.05),HALF_LENGTH)
    results["wire_rotation_relative_error"] = abs(rotated[1]+lecture[1])/abs(rotated[1])
    reversed_field = np.array(circular_loop_field(point,RADIUS,-CURRENT))
    results["current_reversal_relative_error"] = float(np.linalg.norm(reversed_field+reference)/np.linalg.norm(reference))
    results["loop_map_max_abs_By_T"] = max(abs(row[3]) for row in loop_rows)
    results["checks_passed"] = bool(
        results["wire_max_relative_error_vs_finite_exact"]<1e-6
        and results["loop_max_relative_axis_error"]<1e-11
        and results["off_axis_reference_relative_difference"]<1e-11
        and results["wire_rotation_relative_error"]<1e-12
        and results["current_reversal_relative_error"]<1e-11)
    (BASE/"verification.json").write_text(json.dumps(results,indent=2)+"\n",encoding= "utf-8")
    table = "| Half-length L (m) | Total length 2L (m) | Finite/infinite at z=0.05 m | Shortfall |\n|---:|---:|---:|---:|\n"
    for row in results["wire_length_study_at_z005"]:
        table += f'| {row["half_length_m"]:g} | {2*row["half_length_m"]:g} | {row["ratio_to_infinite"]:.6f} | {row["fractional_shortfall"]:.3%} |\n'
    table += "\n| Intervals N | Loop axis relative error | Straight-wire relative error | Loop off-axis relative difference |\n|---:|---:|---:|---:|\n"
    for n,step,axis,wire,off in rows:
        table += f"| {n} | {axis:.3e} | {wire:.3e} | {off:.3e} |\n"
    (BASE/"results.md").write_text(table,encoding="utf-8")
    code = ""
    for name in ("biot_savart.py","build_lab8_report.py"):
        code += f"### {name}\n\n```python\n"+(BASE/name).read_text(encoding="utf-8")+"\n```\n\n"
    (BASE/"code.md").write_text(code,encoding="utf-8")
    print(json.dumps(results,indent=2))
    if not results["checks_passed"]:
        raise RuntimeError("One or more numerical checks failed; review verification.json.")


if __name__ == "__main__":
    main()
