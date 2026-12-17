"""IC 95% por bootstrap de geografia: as 3 instâncias gamma de uma semente são reamostradas juntas."""
from pathlib import Path
import pandas as pd, numpy as np
d=pd.read_csv(Path(__file__).resolve().parent.parent/'resultados'/'rodada4_justos.csv')
k=['familia','semente','politica']
v=d.pivot_table(index=k,columns='plano',values='valor').reset_index()
v['cl']=np.where(v.familia.str.startswith('gamma'),'g',v.familia)+v.semente.astype(str)
rng=np.random.default_rng(1)
def ic(df,col,lab):
    s=df.groupby('cl')[col].agg(['sum','count']); cls=s.index.to_numpy()
    idx=rng.integers(0,len(cls),(10000,len(cls)))
    S=s['sum'].to_numpy()[idx].sum(1); C=s['count'].to_numpy()[idx].sum(1); m=S/C
    print(f"{lab}: média {df[col].mean():.4f} IC [{np.percentile(m,2.5):.4f}; {np.percentile(m,97.5):.4f}] n={len(df)} clusters={len(cls)}")
for pol in ('rotina','reforco'):
    x=v[v.politica==pol].copy()
    x['pd']=1-x.densidade/x.exato; ic(x,'pd',pol+' densidade')
    if pol=='reforco': x['pdc']=1-x.densidade_custo/x.exato; ic(x,'pdc','reforco dens_custo')
    s=x[(x.familia!='sp')&x.exato_f1.notna()].copy(); s['pe']=1-s.exato_f1/s.exato; ic(s,'pe',pol+' PE sintéticas')
