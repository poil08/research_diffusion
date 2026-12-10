"""Rebuild report figures from packaged CSVs: python reproduce_figures.py [report_folder]."""
from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ORDER = ['ssim','lpips_alex','sscd_cosine','fft_frozen_per_condition','fft_frozen_global','fft_full','mse']
LABEL = {'ssim':'SSIM','lpips_alex':'LPIPS','sscd_cosine':'SSCD',
         'fft_frozen_per_condition':'FFT: per-condition','fft_frozen_global':'FFT: R = 0.1',
         'fft_full':'FFT: full spectrum','mse':'MSE / PSNR'}
SHORT = {'ssim':'SSIM','lpips_alex':'LPIPS','sscd_cosine':'SSCD',
         'fft_frozen_per_condition':'FFT\nper-condition','fft_frozen_global':'FFT\nR = 0.1',
         'fft_full':'FFT\nfull','mse':'MSE /\nPSNR'}
CORRUPTIONS = ['gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur','motion_blur','zoom_blur',
               'snow','frost','fog','brightness','contrast','elastic_transform','pixelate','jpeg_compression']
COLORS = ['#116466','#4267AC','#AF4C78','#D0781E','#8D6E1E','#667885','#424242']


def read(root,name):
    with (root/'evidence/evaluation'/name).open(newline='') as f:
        return list(csv.DictReader(f))


def style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#E2E7EE',lw=.7)


def main(root):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':14,
        'axes.labelsize':11,'figure.facecolor':'white','axes.facecolor':'white','text.color':'#182636',
        'axes.labelcolor':'#182636','xtick.color':'#34465B','ytick.color':'#34465B','savefig.facecolor':'white'})
    dest=root/'figures';dest.mkdir(exist_ok=True)
    overall={r['method']:r for r in read(root,'evaluation_overall_top1_top5.csv')}
    fig,ax=plt.subplots(figsize=(11.5,6.4))
    y=np.arange(len(ORDER));height=.32
    for k,offset,color in [(1,-.18,'#245A81'),(5,.18,'#48A99A')]:
        values=[100*float(overall[m][f'top{k}_accuracy']) for m in ORDER]
        ax.barh(y+offset,values,height,color=color,label=f'Top-{k}')
        for yy,v in zip(y+offset,values):ax.text(v+.5,yy,f'{v:.2f}%',va='center',fontsize=10)
    ax.set(yticks=y,yticklabels=[LABEL[m] for m in ORDER],xlim=(0,110),xticks=range(0,101,20),xlabel='Exact-original retrieval accuracy (%)')
    ax.invert_yaxis();style(ax)
    ax.set_title('Held-out matching accuracy',loc='left',pad=36)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=2,frameon=False)
    fig.text(.02,.025,'75 conditions × 1,000 evaluation originals; 1,000 clean candidates per query. Fractional tie credit.\nMSE and PSNR give identical rankings. Fourier cutoffs were selected before evaluation.',fontsize=9,color='#526477')
    fig.subplots_adjust(left=.24,right=.96,top=.83,bottom=.16)
    fig.savefig(dest/'evaluation_overall.png',dpi=180);plt.close(fig)

    comparisons={r['method']:r for r in read(root,'selection_vs_evaluation_overall.csv')}
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),sharey=True)
    for ax,k,color in zip(axes,[1,5],['#245A81','#48A99A']):
        vals=[float(comparisons[m][f'difference_top{k}_percentage_points']) for m in ORDER]
        ax.axvline(0,color='#67788B',lw=1)
        for i,v in enumerate(vals):
            ax.plot([0,v],[i,i],color=color,lw=2)
            ax.scatter(v,i,color=color,s=45,zorder=3)
            ax.annotate(f'{v:+.3f}',(v,i),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
        ax.set(xlim=(-.65,.28),xticks=[-.6,-.4,-.2,0,.2],yticks=y,yticklabels=[LABEL[m] for m in ORDER],
               xlabel='Evaluation minus selection (percentage points)',title=f'Top-{k}')
        style(ax)
    axes[0].invert_yaxis()
    fig.suptitle('Overall accuracy stayed close across the two image groups',x=.02,ha='left',fontsize=16)
    fig.text(.02,.025,'Separate groups of 1,000 originals and separate candidate galleries. Descriptive differences; no confidence intervals shown.',fontsize=9,color='#526477')
    fig.subplots_adjust(left=.23,right=.97,top=.85,bottom=.15,wspace=.15)
    fig.savefig(dest/'selection_evaluation_difference.png',dpi=180);plt.close(fig)

    byc={(r['corruption'],r['method']):r for r in read(root,'evaluation_by_corruption_top1_top5.csv')}
    for k in [1,5]:
        matrix=np.array([[100*float(byc[c,m][f'top{k}_accuracy']) for m in ORDER] for c in CORRUPTIONS])
        fig,ax=plt.subplots(figsize=(11.5,8.6))
        im=ax.imshow(matrix,vmin=0,vmax=100,cmap='viridis',aspect='auto')
        ax.set(xticks=np.arange(len(ORDER)),xticklabels=[SHORT[m] for m in ORDER],
               yticks=np.arange(len(CORRUPTIONS)),yticklabels=[c.replace('_',' ').capitalize() for c in CORRUPTIONS])
        ax.xaxis.tick_top();ax.tick_params(axis='both',length=0,pad=8)
        for i in range(len(CORRUPTIONS)):
            for j in range(len(ORDER)):
                ax.text(j,i,f'{matrix[i,j]:.1f}',ha='center',va='center',fontsize=10,
                    color='#142331' if matrix[i,j]>55 else 'white')
        for edge in [2.5,6.5,9.5]:ax.axhline(edge,color='white',lw=2)
        cb=fig.colorbar(im,ax=ax,pad=.025,fraction=.035);cb.set_label('Accuracy (%)')
        fig.suptitle(f'Top-{k} accuracy varies by corruption type',x=.02,ha='left',fontsize=16)
        fig.text(.02,.025,'Each cell averages five severities (5,000 queries reusing 1,000 originals). Labels rounded to one decimal.\nSame 0–100% color scale for top-1 and top-5. Severity-specific failures can be hidden by these averages.',fontsize=9,color='#526477')
        fig.subplots_adjust(left=.22,right=.94,top=.85,bottom=.11)
        fig.savefig(dest/f'evaluation_corruption_top{k}.png',dpi=180);plt.close(fig)

    bys={(int(r['severity']),r['method']):r for r in read(root,'evaluation_by_severity_top1_top5.csv')}
    fig,axes=plt.subplots(1,2,figsize=(12,6.4),sharey=True)
    for ax,k in zip(axes,[1,5]):
        for m,color,marker in zip(ORDER,COLORS,['o','s','^','D','v','P','X']):
            ax.plot(range(1,6),[100*float(bys[s,m][f'top{k}_accuracy']) for s in range(1,6)],
                    color=color,marker=marker,label=LABEL[m],lw=1.8,ms=5)
        ax.set(xticks=range(1,6),ylim=(0,104),xlabel='Corruption severity setting',title=f'Top-{k}')
        ax.spines[['top','right']].set_visible(False);ax.grid(color='#E2E7EE',lw=.7)
    axes[0].set_ylabel('Exact-original retrieval accuracy (%)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.07),ncol=4,frameon=False,fontsize=9)
    fig.suptitle('Accuracy across severity settings',x=.02,ha='left',fontsize=16)
    fig.text(.02,.02,'Each point averages 15 corruption types (15,000 queries). Severity levels are type-specific settings, not equal distortion amounts.',fontsize=9,color='#526477')
    fig.subplots_adjust(left=.08,right=.97,top=.86,bottom=.29,wspace=.12)
    fig.savefig(dest/'evaluation_severity.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent)
