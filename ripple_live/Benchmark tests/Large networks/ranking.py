from tube import *
import torch,math
from src.models import build_glie_gt_lite,GLIEGraphTransformer,_edge_softmax,graph_to_tensor_data
import torch.nn.functional as F
torch.set_num_threads(1)
@torch.no_grad()
def ranking(model,a,limit=90000):
 # At the empty mask the reachability gate is exactly zero. The derivative of
 # the readout term thus vanishes. Backpropagate the gate via (I+A)^h instead.
 count=a.shape[0];w=(a@np.ones(count)).astype('f')
 d=np.diff(a.indptr).astype('f');w2=(w+a@w).astype('f')
 feats=np.stack([np.log1p(w)/5,np.log1p(d)/8,np.log1p(d)/8,np.log1p(w2)/6,np.zeros_like(w)],axis=1)
 h0=F.gelu(F.linear(torch.from_numpy(feats),model.input_proj.weight[:,1:],model.input_proj.bias))
 h=h0
 incoming=a.T.tocsr().astype('f');incoming.sort_indices()
 ptr=incoming.indptr
 for layer in model.gt_layers:
  out=torch.empty_like(h)
  H=layer.num_heads;D=layer.head_dim
  start=0
  while start<count:
   stop=min(count,start+20000,max(start+1,int(np.searchsorted(ptr,ptr[start]+limit,side='right'))-1))
   sl=slice(ptr[start],ptr[stop]);b=stop-start
   s=torch.from_numpy(incoming.indices[sl].astype('int64'))
   t=torch.from_numpy(np.repeat(np.arange(b),np.diff(ptr[start:stop+1])))
   p=torch.from_numpy(incoming.data[sl])
   old=h[start:stop]
   inp=h[s]
   u=torch.cat((inp,old))
   target=torch.cat((t,torch.arange(b)))
   pp=torch.cat((p,torch.ones(b)))
   bias,gates=layer.precompute_edge_terms(torch.stack([pp,torch.log1p(pp)],1))
   q=layer.q_proj(old).view(b,H,D)[target]
   key=layer.k_proj(u).view(-1,H,D)
   v=layer.v_proj(u).view(-1,H,D)
   logits=(q*key).sum(-1)/math.sqrt(D)+bias
   att=_edge_softmax(logits[None],target,b)[0]
   agg=torch.zeros_like(old).index_add_(0,target,(v*(att*gates).unsqueeze(-1)).flatten(1))
   x=layer.norm1(old+layer.out_proj(agg))
   y=layer.norm2(x+layer.ffn(x))
   skip=torch.zeros_like(old).index_add_(0,t,inp*p[:,None])
   g=torch.sigmoid(model.diff_gate(torch.cat([y,skip],1)))
   out[start:stop]=g*y+(1-g)*skip
   start=stop
  h=out
 scores=np.empty(count,dtype=np.float64)
 for j in range(0,count,20000):
  sl=slice(j,j+20000)
  scores[sl]=(1.05*torch.sigmoid(model.node_readout(torch.cat([h0[sl],h[sl]],1)))).flatten().numpy()
 for _ in range(model.gate_hops):scores+=a@scores
 return scores+1

def check(model):
 import networkx as nx
 g=nx.barabasi_albert_graph(1000,5,seed=17).to_directed()
 for u,v in g.edges:g[u][v]['weight']=float(np.clip(1/g.in_degree(v),.01,.5))
 a=csr_matrix(nx.to_scipy_sparse_array(g,nodelist=range(1000),format='csr'))
 scores=ranking(model,a,900)
 data=graph_to_tensor_data(g)
 mask=torch.zeros((1,len(g)),requires_grad=True)
 pred=model(data,mask).sum()
 ref=torch.autograd.grad(pred,mask)[0].detach().numpy()[0]
 np.testing.assert_allclose(scores,ref,rtol=2e-5,atol=1e-5)
 assert set(np.argsort(-scores)[:100])==set(np.argsort(-ref)[:100])
 print('1,000-node validation passed, max abs diff',abs(scores-ref).max(),flush=True)
if __name__=='__main__':
 root=Path(sys.argv[1])
 for typ in sys.argv[2:]:
  model=build_glie_gt_lite() if typ=='Lite' else GLIEGraphTransformer()
  ck='glie_gt_lite_distilled.pt' if typ=='Lite' else 'glie_gt.pt'
  model.load_state_dict(torch.load(root/'checkpoints'/ck,map_location='cpu',weights_only=True))
  model.eval();check(model)
  t=clock();scores=ranking(model,A);ordering=np.argsort(-scores,kind='stable');sec=clock()-t
  print(typ,'ranking seconds',sec,flush=True)
  np.savez(typ+'ranking.npz',order=ordering,sec=sec)
