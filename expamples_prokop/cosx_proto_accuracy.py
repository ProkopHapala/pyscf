"""COSX prototype: K and exchange force of the GPU integrals against exact/DF. Usage: cosx_proto_accuracy.py m|mt|3 GRID_LEVEL"""
import os,sys,time,numpy as np
sys.path.insert(0,os.path.dirname(__file__))
from pyscf import gto,dft,scf,sgx,lib
import pyscf.sgx.grad.rhf as gs
from pyscf.OpenCL import init_device,get_queue,k_force as kf
from pyscf.OpenCL.gpu_profiles import apply_gpu_profile
import cosx_proto_gpu as cg
H=os.path.expanduser('~/git/SPAMMM/ERC2026/'); n,L=sys.argv[1],int(sys.argv[2])
A={'m':(H+'results/stage1/geom/malonaldehyde_PBE0_def2-tzvp_top.xyz','def2-svp',0),'mt':(H+'results/stage1/geom/malonaldehyde_PBE0_def2-tzvp_top.xyz','def2-tzvp',0),'3':(H+'edge_junction_models/3_rings_stateA.xyz','def2-svp',-1),'7':(H+'edge_junction_models/7_rings_stateA.xyz','def2-svp',-1)}[n]
m=gto.M(atom=A[0],basis=A[1],charge=A[2],spin=abs(A[2]),verbose=0); sl=m.aoslice_by_atom()[:,2:]
if n=='7': init_device(quiet=True); dms=scf.hf.init_guess_by_minao(m)[None]/2
else:
    mf=(dft.UKS if m.spin else dft.RKS)(m,xc='PBE0').density_fit(); mf.grids.level=1; apply_gpu_profile(mf,'production_box_gemm_gto'); mf.kernel(); dms=np.array(mf.make_rdm1()); dms=dms if m.spin else dms[None]/2; print('converged',mf.converged)
    from pyscf.df.grad import rhf as gd; ref=gd.get_k_force(mf.nuc_grad_method(),m,mf.make_rdm1(),engine='cpu'); del mf
q=get_queue(); ns=len(dms); ex=lambda k:-(1 if ns==1 else .5)*np.einsum('sij,sji',dms,k)  # spin density matrices
s=sgx.SGX(m); s.build(level=L); X,wt=s.grids.coords,s.grids.weights; print(n,m.nao,'grid L%d %d'%(L,wt.size))
i=np.floor((X-X.min(0))/3.).astype(int); o=np.lexsort((i[:,2],i[:,1],i[:,0])); X,wt=X[o],wt[o]; pad=-len(wt)%64; X=np.vstack([X,np.repeat(X[-1:],pad,0)]); wt=np.append(wt,np.zeros(pad))
sh,T=kf.contracted_shells(m); ao=m.eval_gto('GTOval',X); Sn=ao.T@(ao*wt[:,None]); proj=(np.eye(m.nao)+np.linalg.solve(Sn,m.intor('int1e_ovlp')))/2; pd=proj@dms
c=cg.Cosx(m,X,sh,((1.,0.),),1e-8,q)
def GK():
    G=[T.T@c.run(T@((ao@p)*wt[:,None]).T).astype(float) for p in pd]; k=np.array([proj.T@(ao.T@g.T) for g in G]); return G,(k+k.transpose(0,2,1))/2
G,k=GK(); w=[]
for _ in range(4): F=T@((ao@pd[0])*wt[:,None]).T; q.finish(); t=time.time(); c.run(F); w.append(time.time()-t)
print('G per density: wall %.3f GPU %.3f s'%(min(w),sum(1e-9*(e.profile.end-e.profile.start) for e in c.ev.values())),{a:round(1e-9*(e.profile.end-e.profile.start),4) for a,e in c.ev.items()},flush=True)
if n!='7':
    dao=m.eval_gto('GTOval_ip',X)
    def frc(ds):
        fm=np.zeros((3,m.nao)); 
        for g,p in zip(G,ds): fm+=np.einsum('xgm,mg->xm',dao,p@g,optimize=True)*(4 if ns==1 else 2)
        return np.array([fm[:,a:b].sum(1) for a,b in sl])
    # overlap-fit response at fixed grid: P=(1+Sn^-1 S)/2, E=-c sum_s Tr[(P D)^T K0(P D)..]; dE = -(4c) Tr[dP D K_half], K_half = P^T... (sym. in both sides)
    c0=(1. if ns==1 else .5); Kn=[ao.T@g.T for g in G]   # K before the left projection, sum_g phi_m G_n
    ds1=m.intor('int1e_ipovlp'); dn=np.einsum('xgm,g,gn->xmn',dao,wt,ao,optimize=True)
    C=sum(d@(k0_+0*k0_.T).T for d,k0_ in zip(dms,Kn))   # D K0^T
    def fit(gridmove):
        out=np.zeros((m.natm,3)); Si=np.linalg.inv(Sn); Pf=Si@m.intor('int1e_ovlp')
        W=4*c0*.5*C  # dE = -sum Tr[dPf W]/1, dPf = Si dS - Si dSn Pf
        for ia,(a,b) in enumerate(sl):
            for x in range(3):
                def der(mat):
                    d=np.zeros_like(Sn); d[a:b]-=mat[x,a:b]; d[:,a:b]-=mat[x,a:b].T; return d
                out[ia,x]=-np.einsum('ij,ji',Si@der(-(-ds1))-Si@der(dn)@Pf,W)
        return out
    fa,fb=frc(dms),frc(pd); fr=fit(0)
    for nm,f in (('D on left',fa),('PD on left',fb),('PD + fit response',fb+fr),('PD - fit response',fb-fr)): print('   force %-20s max|dF| vs DF %.1e of %.2f, net %.1e'%(nm,abs(f-ref).max(),abs(ref).max(),abs(f.sum(0)).max()),flush=True)
