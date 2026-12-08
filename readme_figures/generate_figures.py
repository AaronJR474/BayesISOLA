"""Regenerate README schematics and the reference-independent pruning example."""
from pathlib import Path
import zipfile
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BLUE, TEAL, INK, GREY = '#245779', '#087f83', '#20333f', '#647784'


def workflow():
    fig, ax = plt.subplots(figsize=(13, 7.2), dpi=160)
    ax.set(xlim=(0, 13), ylim=(0, 7.2)); ax.axis('off')
    fig.patch.set_facecolor('white')
    def box(x, y, w, h, title, text, color=BLUE):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04,rounding_size=.09',facecolor='#f3f7f9',edgecolor=color,lw=1.6))
        ax.text(x+.18,y+h-.22,title,fontsize=12.5,weight='bold',color=color,va='top')
        ax.text(x+.18,y+h-.63,text,fontsize=10.5,color=INK,va='top',linespacing=1.35)
    def arrow(x,y,x2,y2):
        ax.annotate('',(x2,y2),(x,y),arrowprops=dict(arrowstyle='-|>',color=GREY,lw=1.6,shrinkA=3,shrinkB=3))
    ax.text(.3,6.92,'From waveforms to an auditable source solution',fontsize=21,weight='bold',color=INK)
    ax.text(.3,6.55,'Native Bayesian inversion  •  optional network diagnostics  •  optional pruning',fontsize=12,color=GREY)
    box(.3,4.85,3.8,1.25,'01  Event and observations','Origin, magnitude, station metadata\nLocal files or FDSN acquisition')
    box(4.6,4.85,3.8,1.25,'02  Prepare observations','Optional QC, channel fallback\nGeometry, frequency and covariance')
    box(8.9,4.85,3.8,1.25,'03  Solve baseline','Green’s functions, centroid grid\nNative inversion and posterior')
    arrow(4.1,5.48,4.6,5.48); arrow(8.4,5.48,8.9,5.48)
    box(8.9,2.95,3.8,1.25,'04  Optional jackknife','Individual LOO, mechanism groups\nInformed collective alternatives',TEAL)
    arrow(10.8,4.85,10.8,4.2)
    box(4.6,2.95,3.8,1.25,'05  Inspect or automate','Manual before/after rerun, or\noptional auto_prune()',TEAL)
    arrow(8.9,3.58,8.4,3.58)
    box(.3,2.95,3.8,1.25,'06  If auto_prune is used','VR > 70%: retain baseline\nOtherwise, up to two trials',TEAL)
    arrow(4.6,3.58,4.1,3.58)
    box(.3,.8,5.9,1.35,'07  First supported trial, or baseline','Check actual network, fit and source support.\nChanged sources: compare held-out residuals.',TEAL)
    arrow(2.2,2.95,2.2,2.15)
    box(6.7,.8,6,1.35,'08  Preserve and report','Baseline, alternatives, audits and uncertainty.\nBoundary and mechanism limitations remain visible.')
    arrow(6.2,1.48,6.7,1.48)
    ax.text(.3,.25,'No reference CMT is used to choose a network. A preferred solution is not a guarantee of absolute accuracy.',fontsize=10.5,color=GREY)
    fig.savefig(HERE/'workflow.png',bbox_inches='tight',pad_inches=.16);plt.close(fig)


def example():
    with zipfile.ZipFile(HERE.parent/'tests/data/pruning_replay_fixture.zip') as z:
        root='2020p147099/v040_R6_VALID/'
        def read(name,trial=False):return pd.read_csv(z.open(root+('candidate_C01/' if trial else '')+name))
        a=read('results/station_jackknife.csv').set_index('station_id'); b=read('results/station_jackknife.csv',True).set_index('station_id')
        a=a.sort_values('full_station_misfit_fraction',ascending=False)
        s=[read('results/solution_summary.csv',t).iloc[0] for t in (False,True)]
        j=[read('results/jackknife_summary.csv',t).iloc[0] for t in (False,True)]
        audit=read('pruning_trials.csv').iloc[0]
    fig,axs=plt.subplots(1,3,figsize=(14,5.6),dpi=170,gridspec_kw={'width_ratios':[1.2,1,1.15]})
    fig.subplots_adjust(left=.07,right=.98,bottom=.19,top=.77,wspace=.46)
    fig.text(.07,.94,'A supported single-station omission',fontsize=22,weight='bold',color=INK)
    fig.text(.07,.88,'2020p147099  |  DCZ omitted  |  internal inversion diagnostics only',fontsize=12,color=GREY)
    names=lambda idx:[x.split('.')[1] for x in idx]
    y=np.arange(len(a)); ax=axs[0]
    ax.barh(y-.18,100*a.full_station_data_energy_fraction,.34,color=BLUE,label='Data energy')
    ax.barh(y+.18,100*a.full_station_misfit_fraction,.34,color=TEAL,label='Residual energy')
    ax.set_yticks(y,names(a.index));ax.invert_yaxis();ax.set_xlabel('Fraction of baseline total (%)');ax.set_title('A  Station influence',loc='left',weight='bold');ax.legend(frameon=False,fontsize=9,loc='lower right')
    ax=axs[1]; vals=np.array([[100*x.variance_reduction for x in s],[100*x.consensus_fraction for x in j]])
    for i,color in enumerate([BLUE,TEAL]):
        bars=ax.bar(np.arange(2)+(i-.5)*.34,vals[:,i],.32,color=color,label=['Baseline','After DCZ'][i]);ax.bar_label(bars,fmt='%.1f',fontsize=9,padding=3)
    ax.set_xticks([0,1],['VR','LOO\nconsensus']);ax.set_ylim(0,116);ax.set_ylabel('%');ax.set_title('B  Fit and support',loc='left',weight='bold');ax.legend(frameon=False,fontsize=9,loc='upper left')
    ax=axs[2]; c=a.index.intersection(b.index);rat=(b.loc[c].heldout_mean_squared_whitened_residual/a.loc[c].heldout_mean_squared_whitened_residual).sort_values()
    ax.scatter(rat,np.arange(len(rat)),color=TEAL,s=35);ax.set_yticks(np.arange(len(rat)),names(rat.index));ax.axvline(1,color=GREY,ls='--');ax.axvline(audit.heldout_median_mse_ratio,color=TEAL,ls=':');ax.set_xscale('log');ax.set_xlabel('Trial / baseline MSE (log scale)');ax.set_title('C  Held-out prediction',loc='left',weight='bold')
    for ax in axs:
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.text(.07,.065,f'Common-network VR gain: {100*audit.predicted_common_gain:+.2f} pp  |  Mean held-out MSE ratio: {audit.heldout_mean_mse_ratio:.3f}  |  Median paired ratio: {audit.heldout_median_mse_ratio:.3f}',fontsize=11,color=INK)
    fig.text(.07,.025,'Held-out ratios below one indicate improvement; independently estimated whitening and time windows limit exact comparability.',fontsize=9.5,color=GREY)
    fig.savefig(HERE/'pruning_example.png',bbox_inches='tight',pad_inches=.15);plt.close(fig)

if __name__=='__main__':
    workflow();example()
