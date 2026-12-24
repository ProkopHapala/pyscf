"""COSX prototype: time of a complete K build (both spins) against DF-K. Usage: cosx_proto_bench.py 3|7 GRID_LEVEL COMPARE_DF(0|1) [conv]"""
# complete K build on the GPU (both spins): F = w phi (P D) -> G -> K = phi^T G, against DF-K
import os,sys,time,numpy as np,pyopencl as cl
sys.path.insert(0,os.path.dirname(__file__))
from pyscf import gto,dft,scf,sgx
from pyscf.OpenCL import init_device,get_queue,get_ctx,k_force as kf,df_k
import cosx_proto_gpu as cg
init_device(quiet=True); q=get_queue(); ctx=get_ctx(); H=os.path.expanduser('~/git/SPAMMM/ERC2026/'); n,L,do_df=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
m=gto.M(atom=H+f'edge_junction_models/{n}_rings_stateA.xyz',basis='def2-svp',charge=-1,spin=1,verbose=0)
t=time.time(); g=sgx.sgx_jk.get_gridss(m,L,1e-10,True); X,wt=g.coords,g.weights
i=np.floor((X-X.min(0))/3.).astype(int); o=np.lexsort((i[:,2],i[:,1],i[:,0])); X,wt=X[o],wt[o]; pad=-len(wt)%64; X=np.vstack([X,np.repeat(X[-1:],pad,0)]); wt=np.append(wt,np.zeros(pad)); ng=len(wt)
sh,T=kf.contracted_shells(m); ao=m.eval_gto('GTOval',X); Sn=ao.T@(ao*wt[:,None]); P=(np.eye(m.nao)+np.linalg.solve(Sn,m.intor('int1e_ovlp')))/2



c=cg.Cosx(m,X,sh,((1.,0.),),1e-8,q,ns=2); nc=c.ncart; t_setup=time.time()-t
if len(sys.argv)>4:
    from pyscf.OpenCL.gpu_profiles import apply_gpu_profile
    mm=dft.UKS(m,xc='PBE0').density_fit(); mm.grids.level=1; apply_gpu_profile(mm,'production_box_gemm_gto'); mm.kernel(); DMS=np.array(mm.make_rdm1()); print('converged',mm.converged); del mm
rng=np.random.default_rng(0); C=np.linalg.eigh(scf.hf.get_hcore(m))[1]; Li=np.linalg.inv(np.linalg.cholesky(m.intor('int1e_ovlp'))); C=np.linalg.eigh(Li@scf.hf.get_hcore(m)@Li.T)[1]; C=Li.T@C
no=[int(x) for x in m.nelec]; dms=np.array([C[:,:k]@C[:,:k].T for k in no]); dms=DMS if len(sys.argv)>4 else dms; W=T@(P@dms)   # W: cart x sph per spin
mf=cl.mem_flags; ro=lambda x: cl.Buffer(ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=np.ascontiguousarray(x,np.float32)); rw=lambda n: cl.Buffer(ctx,mf.READ_WRITE,4*n)
k=cl.Kernel(df_k.build_df_k_program(),'df_x'); TX,TY,RTX,RTY,TK=df_k.TILE_K; Wd,Ls=TX*RTX,TX*TY; loc=cl.LocalMemory(4*Wd*TK),cl.LocalMemory(4*Wd*TK); ev=[]
def gemm(A,B,Xb,M,K,N): ev.append(k(q,(-(-M//Wd)*-(-N//Wd)*Ls,),(Ls,),A,B,Xb,*(np.int32(v) for v in (M,K,N)),*loc))
bphT=ro(ao.T); bwph=ro((ao*wt[:,None]).T); bC=ro(W.transpose(0,1,2).reshape(2*nc,m.nao)); BL=512   # K accumulated in FP64 over blocks of points
bGT=rw(2*nc*m.nao)
def build(prof=False):
    ev.clear(); gemm(bC,bwph,c.bF,2*nc,m.nao,ng); c.launch()   # F[cart,g] = W[cart,ao] (w phi)[ao,g]
    cl_K(); q.finish()
bph=[ro(ao[a:a+BL]) for a in range(0,ng,BL)]
src='''__kernel void gather(__global const float *G, __global float *o, int ng, int g0, int nb) { const int r=get_global_id(0), g=get_global_id(1); o[(size_t)r*nb+g]=G[(size_t)r*ng+g0+g]; }'''
gk=cl.Kernel(cl.Program(ctx,src).build(),'gather'); bg=rw(2*nc*BL); hosts=[]
def cl_K():
    hosts.clear()
    for a,b in zip(range(0,ng,BL),bph):
        nb=min(BL,ng-a); ev.append(gk(q,(2*nc,nb),None,c.bG,bg,np.int32(ng),np.int32(a),np.int32(nb))); gemm(bg,b,bGT,2*nc,nb,m.nao); h=np.empty((2*nc,m.nao),np.float32); cl.enqueue_copy(q,h,bGT,is_blocking=False); hosts.append(h)
def full():
    build(); Kc=np.sum(hosts,axis=0,dtype=float).reshape(2,nc,m.nao); K=np.array([P.T@(T.T@x).T for x in Kc]); return (K+K.transpose(0,2,1))/2
K=full(); w=[]
for _ in range(5): t=time.time(); K=full(); w.append(time.time()-t)
d=lambda e: 1e-9*(e.profile.end-e.profile.start)
print(n,'rings L%d points %d: setup %.2f s; COMPLETE K, both spins: wall %.3f s, GPU: integrals %.3f matrix products %.3f'%(L,ng,t_setup,min(w),sum(map(d,c.ev.values())),sum(map(d,ev))),flush=True)
if do_df:
    mm=dft.UKS(m,xc='PBE0').density_fit(); mm.with_df.k_backend=2; import gc
    for b in (c.bF,c.bG,bphT,bwph,*bph): b.release()
    t0=time.time(); mm.with_df.build(); t1=time.time(); from pyscf.lib import tag_array
    df_k.get_k(mm.with_df,dms); t2=time.time(); w=[]
    for _ in range(4): t=time.time(); Kd=df_k.get_k(mm.with_df,dms); w.append(time.time()-t)
    ex=lambda K: -.5*np.einsum('sij,sji',dms,K)
    print('   DF: tensor %.2f s, first K incl. upload %.2f, K wall %.3f s;  E_x COSX-DF %.0f uHa'%(t1-t0,t2-t1,min(w),1e6*(ex(K)-ex(Kd))),flush=True)

if n=='3' and do_df:
    ex=lambda K: -.5*np.einsum('sij,sji',dms,K)
    t=time.time(); k0=scf.hf.get_jk(m,dms,with_j=False)[1]
    c1=cg.Cosx(m,X,sh,((1.,0.),),1e-8,q); K1=np.array([P.T@(ao.T@(T.T@c1.run(T@((ao@(P@d))*wt[:,None]).T).astype(float)).T) for d in dms]); K1=(K1+K1.transpose(0,2,1))/2
    print('   vs exact E_x uHa: GPU two-spin build %.1f, one-spin + CPU products %.1f, DF %.1f; max|dK| two-spin vs one-spin %.1e'%(1e6*(ex(K)-ex(k0)),1e6*(ex(K1)-ex(k0)),1e6*(ex(Kd)-ex(k0)),abs(K-K1).max()))
