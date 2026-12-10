import torch, numpy as np, time
from common import Sys, fidelity
from mps_native import MPSSys
dev=torch.device('cuda:0')
for n in [6,8,10]:
    S=Sys(n,dev); M=MPSSys(n,dev)
    assert S.THETA==M.THETA and S.shapes==M.shapes
    psi=S.shallow(50,seed=999); th=M.family('shallow',50,999)
    cs=M.split_cores(th); dn=M.to_dense(cs)
    print(n,'fid native-vs-dense family', fidelity(psi,dn).min().item())
    DES=S.design('local'); TAB=S.pauli_tables(DES); OPS=M.ops(DES)
    e1=S.expect(psi,TAB); e2=M.expect(th,OPS); print(' expect err',(e1-e2).abs().max().item())
    th2=torch.randn(50,M.THETA,device=dev)*0.1
    print(' fid err',(fidelity(psi,S.th_to_state(th2))-M.fid(th,th2)).abs().max().item())
    print(' expect err random', (S.expect(S.th_to_state(th2),TAB)-M.expect(th2,OPS)).abs().max().item())
    M4=MPSSys(n,dev,chi=4); thd=M4.family('deep2',20,3)
    g=torch.Generator(device=dev).manual_seed(3)
    a1=np.pi/2+0.6*torch.randn(20,n,generator=g,device=dev); a2=0.6*torch.randn(20,n,generator=g,device=dev); a3=0.6*torch.randn(20,n,generator=g,device=dev)
    st=torch.zeros(20,S.D,dtype=torch.complex64,device=dev); st[:,0]=1; st=S.apply_ry(st,a1)
    for q in range(n-1): st=S.apply_cnot(st,q,q+1)
    st=S.apply_ry(st,a2)
    for q in range(n-1): st=S.apply_cnot(st,q,q+1)
    st=S.apply_ry(st,a3)
    print(' deep2 native-vs-dense', fidelity(st,M4.to_dense(M4.split_cores(thd))).min().item())
for n in [32,64]:
    M=MPSSys(n,dev); th=0.1*torch.randn(4,M.THETA,device=dev); OPS=M.ops(M.design('local'))
    e=M.expect(th,OPS); print(n,'finite',torch.isfinite(e).all().item(), M.fid(th,th).tolist())
M=MPSSys(6,dev); S=Sys(6,dev)
a=S.shallow(10000,seed=1); b=M.to_dense(M.split_cores(M.family('shallow',10000,1)))
print('chunked family == dense stream', fidelity(a,b).min().item())
