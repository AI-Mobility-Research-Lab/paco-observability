#!/usr/bin/env python3
"""Render a schematic of PACO's sector and sequential angular-shadow proxy.

The drawing has no empirical scale. It is an explanation of the configured
model, not a physical ray-surface simulator or a sensor-performance result.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge

ROOT = Path(__file__).resolve().parents[2]
INK = '#213448'
MUTED = '#536474'
BLUE = '#365F8C'
GREEN = '#20877C'
GOLD = '#B77A20'
RED = '#B65C54'
PURPLE = '#8A73A2'


def draw_geometry(output: Path) -> dict:
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5,
                         'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'savefig.facecolor': 'white'})
    fig = plt.figure(figsize=(6.3, 3.35))
    ax = fig.add_axes((0.015, 0.16, 0.69, 0.73))
    ax.set(xlim=(-1.55, 5.35), ylim=(-2.55, 2.55), aspect='equal')
    ax.axis('off')
    tx = []
    def label(x, y, s, size=8.5, color=INK, ha='left', va='center', **kw):
        a = ax.text(x,y,s,fontsize=size,color=color,ha=ha,va=va,**kw)
        tx.append(a)
        return a
    def ftext(x,y,s,size=8.5,**kw):
        a=fig.text(x,y,s,fontsize=size,color=kw.pop('color',INK),**kw);tx.append(a);return a
    def arrow(start, end, **kw):
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=7,
                                    lw=.7,color=kw.pop('color',MUTED),shrinkA=0,shrinkB=0,**kw))

    ftext(.025,.94,'A  Geometric sensing approximation',10,weight='bold')
    ftext(.735,.94,'B  Cause priority',10,weight='bold')
    ftext(.735,.885,'First applicable label',8.2,color=MUTED)
    radius=4.0
    half_fov=35.0
    ax.add_patch(Wedge((0,0),radius,-half_fov,half_fov,facecolor='#F1F6FA',edgecolor='none'))
    ax.add_patch(Arc((0,0),2*radius,2*radius,theta1=-half_fov,theta2=half_fov,
                     color=BLUE,lw=1.0,ls=(0,(4,3))))
    for angle in [-half_fov,half_fov]:
        end=(radius*np.cos(np.deg2rad(angle)),radius*np.sin(np.deg2rad(angle)))
        ax.plot([0,end[0]],[0,end[1]],color=BLUE,lw=.8)
    # Blocker footprint and its complete corner arc. The shaded region denotes
    # an angular-shadow proxy, deliberately not a target-surface visibility map.
    bx,by,bw,bh=1.3,.20,.85,.50
    corners=np.array([[bx,by],[bx+bw,by],[bx+bw,by+bh],[bx,by+bh]])
    angles=np.rad2deg(np.arctan2(corners[:,1],corners[:,0]))
    amin,amax=float(angles.min()),float(angles.max())
    ax.add_patch(Wedge((0,0),radius,amin,amax,width=radius-1.30,
                       facecolor='#E9D9BC',alpha=.80,edgecolor='none'))
    for angle in [amin,amax]:
        end=(radius*np.cos(np.deg2rad(angle)),radius*np.sin(np.deg2rad(angle)))
        ax.plot([0,end[0]],[0,end[1]],color=GOLD,lw=.65,ls=(0,(2,2)))
    ax.add_patch(Rectangle((bx,by),bw,bh,facecolor='#CED5DC',edgecolor=MUTED,lw=.9))
    ax.scatter(corners[:,0],corners[:,1],s=8,color=MUTED,zorder=5)
    label(1.725,.45,'Vehicle',8.1,ha='center')
    label(1.15,1.64,'Corner-arc\nshadow proxy',8.5,color=GOLD,ha='center',linespacing=1.2)
    arrow((1.60,1.39),(2.45,1.02),color=GOLD)
    ax.add_patch(Arc((0,0),1.28,1.28,theta1=amin,theta2=amax,color=GOLD,lw=1.1))
    # Ego center and forward-offset sensor origin are distinct.
    ax.add_patch(Rectangle((-.98,-.29),1.08,.58,facecolor='#E4EBF2',edgecolor=BLUE,lw=.9))
    ax.scatter([-.44],[0],s=12,color=BLUE,zorder=6)
    ax.scatter([0],[0],s=17,color=INK,zorder=7)
    label(-.56,.48,'Ego',8.5,color=BLUE,ha='center')
    label(-.65,-1.00,'Sensor origin',8.5,ha='center')
    arrow((-.75,-.82),(-.07,-.09))
    ax.add_patch(FancyArrowPatch((-.44,-.44),(0,-.44),arrowstyle='<->',
                                mutation_scale=6,lw=.75,color=BLUE,shrinkA=0,shrinkB=0))
    label(-.22,-.68,r'$\delta$',9.0,color=BLUE,ha='center')
    arrow((.12,0),(1.0,0))
    ax.add_patch(Arc((0,0),2.15,2.15,theta1=-half_fov,theta2=half_fov,color=BLUE,lw=.7))
    label(.81,-.83,r'$\phi$',10,color=BLUE,ha='center')

    # The four example targets are explanatory only; no empirical values appear.
    points=[(2.55,-1.00,GREEN),(3.12,1.20,RED),(4.58,-.12,GOLD),(.67,-1.97,PURPLE)]
    for x,y,c in points:
        ax.scatter([x],[y],s=27,color=c,edgecolors='white',linewidths=.7,zorder=10)
    label(2.55,-.73,'Visible',8.5,color=GREEN,ha='center')
    label(3.10,1.48,'Occluded',8.5,color=RED,ha='center')
    label(4.56,-.49,'Out of\nrange',8.3,color=GOLD,ha='center',linespacing=1.2)
    label(.67,-2.28,'Outside FOV',8.5,color=PURPLE,ha='center')
    label(3.55,-1.66,r'$R_{\max}$',9.3,color=BLUE,ha='center')
    arrow((3.77,-1.45),(3.88,-.94))

    # A separate ordered rule list makes overlap between restrictions explicit.
    rule_ax=fig.add_axes((.725,.18,.26,.66))
    rule_ax.set(xlim=(0,1),ylim=(0,1));rule_ax.axis('off')
    colors=[PURPLE,GOLD,RED,GREEN]
    labels=['Outside FOV','Outside range','Occluded','Visible']
    for i,(title,c) in enumerate(zip(labels,colors)):
        y=.80-i*.245
        rule_ax.add_patch(FancyBboxPatch((.02,y),.96,.16,boxstyle='round,pad=0,rounding_size=.025',
                                        edgecolor=c,facecolor='#F9FAFB',lw=.8))
        a=rule_ax.text(.50,y+.08,title,ha='center',va='center',fontsize=8.5,color=c,weight='bold');tx.append(a)
        if i<3:
            rule_ax.add_patch(FancyArrowPatch((.50,y-.01),(.50,y-.067),arrowstyle='-|>',
                                              mutation_scale=7,lw=.7,color=MUTED))
            a=rule_ax.text(.59,y-.04,'else',fontsize=8.1,color=MUTED,ha='left',va='center');tx.append(a)
    ftext(.025,.090,'Range tests include the near-blind region. Only cars and trucks cast shadows.',8.1,color=MUTED)
    ftext(.025,.035,'Schematic only: target-center tests and angular shadows approximate geometric visibility.',8.1,color=MUTED)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output.with_suffix('.pdf'),metadata={'Title':'PACO geometric visibility model schematic','Creator':Path(__file__).name,'CreationDate':None,'ModDate':None})
    fig.savefig(output.with_suffix('.png'),dpi=220)
    fig.canvas.draw();renderer=fig.canvas.get_renderer();bounds=fig.bbox
    overflow=[a.get_text() for a in tx if (a.get_window_extent(renderer).x0<0 or a.get_window_extent(renderer).y0<0 or a.get_window_extent(renderer).x1>bounds.x1 or a.get_window_extent(renderer).y1>bounds.y1)]
    audit={'size_inches':[6.3,3.35],'minimum_font_pt':min(a.get_fontsize() for a in tx),'canvas_text_overflow':overflow,'empirical_scale':False}
    plt.close(fig)
    if overflow: raise RuntimeError(overflow)
    return audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'figures/tits/geometry')
    args=parser.parse_args()
    print(json.dumps(draw_geometry(args.output),indent=2))

if __name__=='__main__':main()
