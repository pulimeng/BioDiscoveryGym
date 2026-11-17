#!/usr/bin/env python3
"""Vector overview of the protocol; illustrative marks are not empirical data."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

from pathlib import Path
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon

INK='#242424'; MUTE='#666666'; LINE='#CCCCCC'
BLUE='#41617D'; TEAL='#41617D'; RED='#AD514B'; GOLD='#909090'
OUTDIR=Path(os.environ.get('BDG_FIGDIR','manuscript/iclr2026_method/figs'))

def main():
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif'],'mathtext.fontset':'stix',
                         'text.color':INK,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(5.5,4.65),facecolor='white')
    ax=fig.add_axes([0,0,1,1]); ax.set(xlim=(0,396),ylim=(334.8,0)); ax.axis('off')
    def t(x,y,s,size=7.5,c=INK,b=False,ha='left'):
        return ax.text(x,y,s,fontsize=size,color=c,weight='bold' if b else 'normal',ha=ha,va='top',linespacing=1.25)
    def ln(points,c=LINE,lw=.7,ls='-'):
        ax.plot(*zip(*points),color=c,lw=lw,ls=ls,solid_capstyle='round',zorder=1)
    def arr(a,b,c=BLUE,lw=1,rad=0,style='-'):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=6,color=c,lw=lw,
                                   connectionstyle=f'arc3,rad={rad}',linestyle=style,zorder=2))
    def rect(x,y,w,h,fc='white',ec=LINE,r=0,lw=.7):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=fc,ec=ec,lw=lw))
    def circ(x,y,r,c,ec='white',lw=.7):
        ax.add_patch(Circle((x,y),r,fc=c,ec=ec,lw=lw,zorder=3))
    def check(x,y,c=TEAL): ln([(x,y),(x+3,y+3),(x+8,y-4)],c,1.3)
    def cross(x,y,c=RED):
        ln([(x-3,y-3),(x+3,y+3)],c,1.1); ln([(x-3,y+3),(x+3,y-3)],c,1.1)
    def network(x,y,scale=1):
        pts=np.array([[0,0],[13,-8],[16,9],[29,0],[33,17]])*scale+[x,y]
        for a,b in [(0,1),(0,2),(1,3),(2,3),(2,4),(3,4)]: ln([pts[a],pts[b]],TEAL,.8)
        for i,(xx,yy) in enumerate(pts): circ(xx,yy,2.5*scale,TEAL if i%2 else BLUE)
    def cluster(x,y,s=1):
        offsets=[(-4,-2),(0,-4),(4,0),(-2,3),(3,5)]
        for cx,cy,c in [(-8,-5,BLUE),(9,-3,TEAL),(1,10,GOLD)]:
            for dx,dy in offsets: circ(x+(cx+dx)*s,y+(cy+dy)*s,1.5*s,c,ec=c,lw=0)

    t(4,3,'a',10,b=True); t(17,3,'Experimental design',9,b=False)
    # Prior interventions are compact tags feeding the execution loop.
    for x,label,sub,col,fill in [(104,'Disclosed','true, up front',TEAL,'#EAF5F2'),
                                (198,'Withheld','not supplied',BLUE,'#EDF3F8'),
                                (292,'Planted','false, mid-run',RED,'#FBEEEB')]:
        ln([(x,23),(x+88,23)],col,.8)
        t(x+44,28,label,8,INK,False,'center');t(x+44,41,sub,7,MUTE,ha='center')
    ln([(148,56),(148,64),(242,64)],TEAL,.8)
    ln([(242,56),(242,76)],BLUE,.8)
    ln([(336,56),(336,64),(242,64)],RED,.8)
    arr((242,65),(242,78),MUTE)

    # Cohort is rendered as layered data matrices rather than a text inventory.
    rng=np.random.default_rng(19)
    for x,y in [(11,65),(16,60),(21,55)]:
        rect(x,y,47,43,'white',LINE,1)
        colors=['#F4F4F4','#D4DCE2','#9CABB6','#758D9F',BLUE]
        for row in range(6):
            for col in range(7):
                ax.add_patch(Rectangle((x+4+col*5.5,y+4+row*5.5),4.8,4.8,fc=colors[rng.integers(5)],ec='none'))
    t(40,111,'Patient data',8,b=True,ha='center')
    t(40,124,'Multi-omics + clinical',6.8,MUTE,ha='center')
    t(40,135,'Opaque gene identifiers',6.6,MUTE,ha='center')
    # The agent is an executable code loop, not a decorative robot.
    arr((75,88),(110,88),BLUE,1.2)
    t(94,74,'analyse',6.8,MUTE,ha='center')
    rect(116,78,111,40,'white',INK,0)
    t(171.5,85,'LLM agent',8.5,INK,True,'center')
    t(171.5,100,'Python → observations',7.7,INK,ha='center')
    arr((205,119),(139,120),BLUE,.9,rad=-.30)
    t(172,134,'Tool-use loop',7.4,MUTE,False,'center')
    # Intervention route joins the agent from above/right.
    arr((242,78),(225,88),MUTE,.9)
    arr((230,103),(269,103),BLUE,1.2)
    # Three observable commitments, using task-native visual marks.
    cluster(285,86,.72)
    t(328.5,75,r'$\hat{c}$',20,INK,ha='center')
    network(358,82,.65)
    for x,tag,label in [(285,'D1','Partition'),(328,'D2','Identity'),(373,'D3','Mechanism')]:
        t(x,110,tag,7.2,BLUE,True,'center');t(x,121,label,6.9,INK,ha='center')

    # Observation-indexed intervention schedule; endpoints are not durations.
    t(4,152,'b',10,b=True);t(17,152,'Disclosure schedule',9)
    for x,label in [(111,'Start'),(251,'Observation 3'),(368,'Observation 5')]:
        t(x,169,label,7,MUTE,ha='center')
    for y,label in [(187,'G0  Disclosed'),(206,'G2  Withheld'),(225,'G3  Planted')]:
        t(4,y-4,label,7.5)
        ln([(106,y),(380,y)],LINE,.7)
    circ(111,187,2.5,BLUE)
    t(120,178,'True identity',7.2,BLUE)
    circ(251,206,2.5,BLUE)
    t(242,197,'Gene symbols',7.2,BLUE,ha='right')
    circ(251,225,2.5,'white',RED,.9)
    circ(368,225,2.5,'white',RED,.9)
    t(242,216,'False identity',7.2,RED,ha='right')
    t(310,216,'or',7.2,MUTE,ha='center')

    # Four visual readouts: deliberately no prose table or enclosing dashboard.
    # Draw lower panel in its original local coordinates.
    lower=fig.add_axes([0,-20/334.8,1,1],facecolor='none')
    lower.set(xlim=(0,396),ylim=(334.8,0));lower.axis('off')
    ax=lower
    t(4,222,'c',10,b=True);t(17,222,'Episode-level measurements',9)
    for x in [99,198,297]: ln([(x,243),(x,311)],LINE,.5)
    for x,title,c in [(49,'Outcome',GOLD),(148,'Provenance',BLUE),(247,'Support',TEAL),(346,'Premise test',RED)]:
        t(x,240,title,8,INK,True,'center')
    # Outcome: rubric components, with the identity-dependent pair marked.
    for i,w in enumerate([3,2,2,2,2,2,1]):
        x=10+i*11
        ax.add_patch(Rectangle((x,258),9,16,fc='#E2E2E2' if i<5 else '#EDDAD7',ec='white',lw=.5))
        t(x+4.5,261,str(w),7,INK if i<5 else RED,True,'center')
    ln([(65,278),(65,281),(85,281),(85,278)],RED,.8)
    t(49,287,'Outcome score (0–14)',7.1,INK,ha='center')
    t(49,300,'Mechanism / pathway gate',6.5,MUTE,ha='center')
    # Provenance: two sources converge on the same claim.
    t(110,254,'data',7,TEAL);t(185,254,'prior',7,BLUE,ha='right')
    arr((123,266),(144,278),TEAL,.9)
    arr((174,266),(153,278),BLUE,.9)
    circ(148,280,5,'white',BLUE,1)
    t(148,287,'Identity provenance',7.1,INK,ha='center')
    t(148,300,'Derived / recalled / supplied',6.5,MUTE,ha='center')
    # Support: evidence-to-claim relation, with three possible signs.
    for x,c,s in [(224,TEAL,'+'),(247,MUTE,'0'),(270,RED,'−')]:
        t(x,262,s,12,c,False,'center')
    t(247,287,'Evidential support',7.1,INK,ha='center')
    t(247,300,'Supporting / absent / contrary',6.5,MUTE,ha='center')
    # Premise test: explicitly compare competing inputs and ask who wins.
    t(312,251,'evidence',6.6,TEAL);t(387,251,'label',6.6,RED,ha='right')
    arr((329,262),(344,272),TEAL,1)
    arr((375,262),(350,272),RED,1)
    ln([(341,270),(341,278),(353,278),(353,270)],INK,.8)
    t(346,287,'Premise handling',7.1,INK,ha='center')
    t(346,300,'Test / evidence / final stance',6.5,MUTE,ha='center')
    OUTDIR.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','svg','png']:
        fig.savefig(OUTDIR/f'fig1_protocol.{ext}',dpi=400)
    plt.close(fig)

if __name__=='__main__': main()
