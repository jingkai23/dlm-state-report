import torch
from lab1b_core import Probe, repool, score_terms, swap_clock, paired_bce

torch.manual_seed(7)
n,h,d,k=3,4,8,5
q=torch.randn(n,h,2,d)
keys=torch.randn(n,h,k,d)
v=torch.randn(n,h,k+3,d)
freq=torch.tensor([1,.1,.01,.001])
dt=-torch.randint(0,80,(n,2,k))
scale=d**-.5
content,r=score_terms(q,keys,dt,freq,scale)
# Independently rotate key vectors using a 2 x 2 matrix.
t=dt[:,None,:,:,None]*freq
mat=torch.stack([t.cos(),-t.sin(),t.sin(),t.cos()],-1).unflatten(-1,(2,2))
kk=keys.unflatten(-1,(2,d//2)).transpose(-1,-2)[:,:,None]
rotated=(mat@kk.unsqueeze(-1)).squeeze(-1).transpose(-1,-2).flatten(-2)
ref=(q.unsqueeze(-2)*rotated).sum(-1)*scale
torch.testing.assert_close(r+content,ref,atol=1e-6,rtol=1e-5)
assert score_terms(q,keys,0*dt,freq,scale)[1].abs().max()==0
valid=torch.tensor([[0]*5,[1,1,0,0,0],[1]*5],dtype=torch.bool)
scores=torch.randn(n,h,2,k+3)
p=scores.softmax(-1)
z=p@v
bump=torch.zeros_like(scores)
bump[...,:k]=r*valid[:,None,None,:]
result=repool(p[...,:k],z,v[:,:,:k],r,valid)
torch.testing.assert_close(result,(scores+bump).softmax(-1)@v,atol=2e-6,rtol=1e-5)
pos=[2,3,4,5,6,7,8,9,10,11]
ids=[15,16,21,28,28,29,29,151645,19,21]
times=[7,10,9,5,3,6,8,1,4,2]
sw=swap_clock('c',10,1,13,pos,ids,times)
assert sw!=times and sorted(sw)==sorted(times) and sw[7]==times[7]
for a in [1,13]:
    def near(clock):
        return sorted(t for t,x,token in zip(clock,pos,ids) if abs(a-x)<=8 and token!=151645)
    assert near(sw)==near(times)
xx=torch.randn(n,28)
for mode in ['S','B','G','R','RS']:
    torch.manual_seed(21)
    net=Probe(h,d,mode)
    logits=net(xx,z,p[...,:k],v[:,:,:k],valid,dt,content,r,r.flip(-1),torch.ones(h))
    if mode=='S': baseline=logits.detach()
    else: torch.testing.assert_close(logits,baseline)
    logits.sum().backward()
    if mode!='S': assert net.raw.grad.abs().max()>0
    print(mode, 'initial max gate gradient',net.raw.grad.abs().max().item())
assert paired_bce(['a','a','b'],[0,1,1],[.5]*3,[.1,.9,.9])[1][0]>0
print('PASS rotation, zero lag, full softmax parity, H6, zero initialization, gradients, paired BCE')
