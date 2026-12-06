"""Visualizations of validation comparisons and final held-out evaluation."""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from src.evaluation.metrics import LABELS


def plot_grid(result):
    grid=pd.DataFrame(result['grid_validation'])
    grid['setting']=grid.apply(lambda r:f"{r.ngram_range} / C={r.C:g} / {r.class_weight}",axis=1)
    fig,ax=plt.subplots(figsize=(9,6))
    sns.barplot(data=grid,x='macro_f1',y='setting',ax=ax,color='#4178a8')
    ax.axvline(result['baseline_validation']['macro_f1'],ls='--',color='gray',label='Majority baseline')
    ax.set(xlim=(0,1),title='Validation Macro-F1 (all 12 configurations)',xlabel='Macro-F1',ylabel='')
    ax.legend(); fig.tight_layout()
    return fig


def plot_confusion(result):
    fig,ax=plt.subplots(figsize=(6,5))
    sns.heatmap(result['test']['confusion_matrix'],annot=True,fmt='d',cmap='Blues',
                xticklabels=LABELS,yticklabels=LABELS,ax=ax)
    ax.set(title='Locked model: test confusion matrix',xlabel='Predicted',ylabel='Actual')
    fig.tight_layout()
    return fig
