#!/usr/bin/env python3
'''Stage timing of an MD step, df_build_mode j_only vs j_direct interleaved: bench_md_stages.py PTCDA 6-31g (repo root, idle machine).'''
import sys,time,numpy as np
sys.path.insert(0,'expamples_prokop')
from bench_md_scf_cycle import read_xyz
from pyscf import gto,dft,lib
from pyscf.OpenCL import gpu_profiles as P,xc_grid,j_engine
from pyscf.df import df as D
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile
name,basis=sys.argv[1:3]; t=time.perf_counter; acc={}
def wrap(o,n,k):
    f=getattr(o,n)
    def w(*a,**kw):
        t0=t(); r=f(*a,**kw); acc[k]=acc.get(k,0)+t()-t0; return r
    setattr(o,n,w)
wrap(P,'apply_gpu_profile','setup'); wrap(P,'prepare_df_for_scf','  df job'); wrap(D.DF,'_factor_metric','    metric'); wrap(xc_grid,'setup_xc_grid_gpu','  xc setup'); wrap(xc_grid.XCGridPlan,'nr_rks_hermite_onthefly','xc'); wrap(D.DF,'get_jk','j'); wrap(dft.rks.RKS,'get_veff','veff (incl setup)'); wrap(j_engine,'df_j_force','force J kernel+pairs'); wrap(xc_grid.XCGridPlan,'nr_rks_xc_force','force xc'); wrap(j_engine.DirectJ,'__init__','    DirectJ maps')
m=gto.M(atom=read_xyz(name),basis=basis,verbose=0); R=m.atom_coords(); V=np.random.default_rng(0).normal(size=R.shape)*.01
G={}
for mode in ('j_only','j_direct'):
    mf=dft.RKS(m,xc='PBE').density_fit(); mf.grids.level=2; apply_gpu_profile(mf,'production_box_gemm_gto',df_build_mode=mode); G[mode]=mf.nuc_grad_method().as_scanner()
    for i in range(7): G[mode](m.set_geom_(R+i*V,unit='Bohr',inplace=False))
for rep in range(2):
    for mode,g in G.items():
        res=[]
        for i in range(7+2*rep,9+2*rep):
            acc.clear(); a=t(); mol=m.set_geom_(R+i*V,unit='Bohr',inplace=False); e=g(mol); acc['TOTAL']=t()-a; acc['cycles']=g.base.cycles/1e3; res.append(dict(acc))
        print(mode,' '.join('%s %.0f |'%(k.strip(),np.mean([r[k] for r in res])*1e3) for k in res[0]),flush=True)
