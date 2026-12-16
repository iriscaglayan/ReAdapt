"""EM convergence check (Supplementary Fig. S2 data): runs ReAdapt for 12 EM rounds on the benchmark and records phase error and profile change per round.
Writes results/em_rounds_check.csv. Takes about 10 minutes."""
import os, sys
os.makedirs("results/paper_figs", exist_ok=True); os.chdir("results")   # run from the repository root
sys.path.insert(0, "..")
# ---- step 1 ----
import sys, os, json, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
D='..'; sys.path.insert(0,D)
from radapt import fit_alpha, purify, fit_adapted, EPS
from bench_utils import split_donors, phase_genes, contaminant_markers, evaluate, reference_profiles
from run_benchmark import CONDITIONS, contaminate, run_rctd_split
types=['Stromal','Epithelial']; phases=['Proliferative','Secretory']
A=ad.read_h5ad(f'{D}/heca_subset.h5ad')
X=A.layers['counts'] if 'counts' in A.layers else A.X
X=X.toarray() if sp.issparse(X) else np.asarray(X)
obs=A.obs[['cell_type','phase','donor']].astype(str).reset_index(drop=True)
k=obs.cell_type.isin(types).values&obs.phase.isin(phases).values; X,obs=X[k],obs[k].reset_index(drop=True)
kg=(X>0).sum(0)>=10; X=X[:,kg]; genes=list(np.asarray(A.var_names)[kg]); print(X.shape)
res=pd.read_csv(f'{D}/out_heca/results.csv')
rows=[]; NR=12
for seed in range(3):
    rng=np.random.default_rng(seed); donors=split_donors(obs,phases,rng)
    ref_m=obs.donor.isin(sum([donors[p]['ref'] for p in phases],[])).values
    pgenes=phase_genes(X[ref_m],obs[ref_m],types,phases)
    Rpb={ph:reference_profiles(X[ref_m&(obs.phase==ph).values],obs.cell_type.values[ref_m&(obs.phase==ph).values],types) for ph in phases}
    markers=contaminant_markers(Rpb[phases[0]]+Rpb[phases[1]],types)
    det_p=rng.beta(0.3*5,0.7*5,size=X.shape[1]); tgt=~ref_m
    Xthin=np.zeros_like(X,dtype=float); Xthin[tgt]=rng.binomial(X[tgt].astype(np.int64),det_p[None,:])
    obs_t=obs[tgt].reset_index(drop=True)
    for cond,thinned,cmean in CONDITIONS:
        Xc=np.zeros_like(X,dtype=float); Y=np.zeros_like(X,dtype=float)
        Xc[tgt]=Xthin[tgt] if thinned else X[tgt]
        Y[tgt],_=contaminate(Xc[tgt],obs_t,types,cmean,seed)
        refmode='mismatched'
        sub=res[(res.seed==seed)&(res.cond==cond)&(res.ref==refmode)]
        t2=float(sub[sub.method=='reg_mix'].tau2.iloc[0]) if 'reg_mix' in set(sub.method) else 0.2
        # tau chosen for reg_mix from val_scores
        vs=json.loads(sub[sub.method=='val_scores'].extra.iloc[0])['reg_mix']; t2=float(min(vs,key=lambda q:vs[q][1]))
        Ypur={r:np.zeros_like(Y) for r in range(1,NR+1)}; drift={r:[] for r in range(1,NR+1)}
        mtest=obs.donor.isin(sum([donors[p]['test'] for p in phases],[])).values
        for ph in phases:
            rph=[p for p in phases if p!=ph][0]
            rm=ref_m&(obs.phase==rph).values; tm=tgt&(obs.phase==ph).values
            wd=f'{D}/out_heca/rctd/s{seed}_{cond}_{refmode}_{ph}'
            w,P,Rsp,rt=run_rctd_split(wd,X[rm],obs.cell_type.values[rm],Y[tm],genes,2)
            R=Rsp.loc[types,genes].values+1e-8; R=R/R.sum(1,keepdims=True)
            ok=w.first_type.notna().values
            p_=np.where(ok,w.first_type.values,obs.cell_type.values[tm])
            q_=np.where(ok,w.second_type.values,[types[1-types.index(t)] for t in obs.cell_type.values[tm]])
            q_=np.array([qq if qq!=pp and qq in types else types[1-types.index(pp)] for pp,qq in zip(p_,q_)])
            a0=np.clip(np.where(ok,w.w_first.values/(w.w_first.values+w.w_second.values),0.99),1e-4,1-1e-4)
            sel=mtest[tm]; Yo=Y[tm][sel]; pi_=np.array([types.index(t) for t in p_[sel]]); qi_=np.array([types.index(t) for t in q_[sel]])
            a=a0[sel].copy(); keep=a>=0.8; K,G=R.shape; pi=np.bincount(pi_,minlength=K)/len(pi_)
            M=R.copy(); n=Yo.sum(1); idx=np.where(tm)[0][sel]
            for r in range(1,NR+1):
                num=a[:,None]*M[pi_]; frac=num/(num+(1-a[:,None])*M[qi_]+EPS)
                S=np.zeros((K,G)); N=np.zeros(K)
                for kk in range(K):
                    mp=keep&(pi_==kk); mq=keep&(qi_==kk)
                    S[kk]=(Yo[mp]*frac[mp]).sum(0)+(Yo[mq]*(1-frac[mq])).sum(0)
                    N[kk]=(n[mp]*a[mp]).sum()+(n[mq]*(1-a[mq])).sum()
                Mn,_,_=fit_adapted(S,N,R,pi,t2)
                big=(Mn>1e-4)  # genes above 1 per 10k
                drift[r].append(np.median(np.abs(np.log(Mn[big]/M[big]))))
                drift[r].append(np.max(np.abs(np.log(Mn[big]/M[big]))))
                M=Mn; a=fit_alpha(Yo,M[pi_],M[qi_],a0=a)
                Ypur[r][idx]=purify(Yo,a,M[pi_],M[qi_])
        for r in range(1,NR+1):
            mae,lfc,resid=evaluate(Xc[mtest],Ypur[r][mtest],obs[mtest].reset_index(drop=True),types,phases,pgenes,markers)
            rows.append(dict(seed=seed,cond=cond,tau2=t2,round=r,lfc_err=lfc,resid=resid,
                             med_change=np.mean(drift[r][0::2]),max_change=np.max(drift[r][1::2])))
        ref5=sub[sub.method=='reg_mix'].lfc_err.iloc[0]
        print(seed,cond,'tau2',t2,'round5',round([x for x in rows if x['seed']==seed and x['cond']==cond and x['round']==5][0]['lfc_err'],5),'published',round(ref5,5))
conv=pd.DataFrame(rows)
conv.to_csv('em_rounds_check.csv',index=False)

