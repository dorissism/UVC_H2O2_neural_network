import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
d=pd.read_csv('Figure_5_data.csv')
fig,axes=plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
for ax,x,y,label,unit in zip(axes,['k_experimental','GWP_calculated_reference'],['k_predicted','GWP_predicted'],['Experimental k','Calculated reference GWP'],['min⁻¹','kg CO₂-eq FU⁻¹']):
    a,b=d[x],d[y]; hi=max(a.max(),b.max())*1.12
    ax.plot([0,hi],[0,hi],'--',color='gray',linewidth=1)
    ax.scatter(a,b,color='black',s=28)
    for i,(u,v) in enumerate(zip(a,b)):
        ax.annotate(str(i+1),(u,v),xytext=(5,5 if i%2==0 else -10),textcoords='offset points',fontsize=8)
    ax.set(xlim=(0,hi),ylim=(0,hi),xlabel=f'{label} ({unit})',ylabel=f'ANN-predicted {"k" if x.startswith("k") else "GWP"} ({unit})')
    ax.set_aspect('equal'); ax.text(.04,.96,f'R² = {r2_score(a,b):.4f}\nMAPE = {100*mean_absolute_percentage_error(a,b):.2f}%',transform=ax.transAxes,va='top')
for ax,l in zip(axes,['(a)','(b)']): ax.set_title(l,loc='left')
fig.savefig('Figure_5_regenerated.svg');fig.savefig('Figure_5_regenerated.png',dpi=600)
