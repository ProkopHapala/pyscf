#!/usr/bin/env python3
'''Where an MD step goes: setup + first SCF cycle, further cycles, forces; upper bound for one SCF step per MD step (doc/tasks/Shadow_dynamics.md). About 1 minute.

  PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python3 expamples_prokop/bench_md_split.py
'''
import time
import numpy as np
from pyscf import gto, dft
from bench_md_scf_cycle import read_xyz
from pyscf.OpenCL import gpu_profiles as gp
def go(name,at,basis,xc,ev,k,n=22,lv=2,**kw):
    m=gto.M(atom=at,basis=basis,verbose=0); mf=dft.RKS(m,xc=xc).density_fit(); mf.grids.level=lv; mf.nlcgrids.level=1; gp.apply_gpu_profile(mf,'production_box_gemm_gto',xc_eval=ev,k_backend=k,**kw); mf.conv_tol_grad=1e-5
    g=mf.nuc_grad_method().as_scanner(); b=g.base; x=m.atom_coords(); ms=m.atom_mass_list(isotope_avg=True)[:,None]*1822.888; v=np.random.default_rng(1).normal(size=x.shape)*np.sqrt(300*3.1668e-6/ms); dt=.5*41.341; F=None; P=[]; C=[]; N=[]; FF=[]; T=[]
    for i in range(n):
        t=[]; b.callback=lambda e: t.append(time.time()); a=time.time(); e,f=g(m.set_geom_(x,unit='Bohr',inplace=False)); z=time.time()
        if i>=6: P.append(t[0]-a); C+=list(np.diff(t)); N.append(len(t)); FF.append(z-t[-1]); T.append(z-a)
        if F is not None: v=v-.5*dt*f/ms
        v=v-.5*dt*f/ms; x=x+dt*v; F=f
    P,C,FF,T=(1e3*np.median(q) for q in (P,C,FF,T)); N=np.mean(N)
    print(f'{name}: step {T:.0f} ms, cycles {N:.1f} | setup + 1st cycle {P:.0f}, further cycle {C:.0f}, after SCF (forces) {FF:.0f} | bound with 1 Fock build {T/(P+FF):.2f}x, 2 builds {T/(P+FF+C):.2f}x',flush=True)
b=read_xyz('benzene')
go('benzene PBE/SVP',b,'def2-svp','PBE',None,2)
go('benzene PBE0/SVP COSX',b,'def2-svp','PBE0',None,3)
go('benzene wB97M-V/SVP COSX',b,'def2-svp','WB97M_V','cpu',3)
go('benzene wB97M-V/SVP COSX coarse 0',b,'def2-svp','WB97M_V','cpu',3,xc_coarse_level=0)
