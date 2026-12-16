from __future__ import annotations
import math
import numpy as np,torch
from torch import nn

class LoRALinear(nn.Module):
 def __init__(self,inp,out,r=8,alpha=16,drop=.05):
  super().__init__();self.base=nn.Linear(inp,out);self.a=nn.Linear(inp,r,bias=False);self.b=nn.Linear(r,out,bias=False);self.scale=alpha/r;self.drop=nn.Dropout(drop);nn.init.kaiming_uniform_(self.a.weight,a=math.sqrt(5));nn.init.zeros_(self.b.weight)
 def forward(self,x):return self.base(x)+self.b(self.a(self.drop(x)))*self.scale

class SelfAttention(nn.Module):
 def __init__(self,d=128,h=4):super().__init__();self.h=h;self.dk=d//h;self.q=LoRALinear(d,d);self.k=LoRALinear(d,d);self.v=LoRALinear(d,d);self.o=LoRALinear(d,d)
 def forward(self,x):
  b,t,d=x.shape
  def sh(z):return z.view(b,t,self.h,self.dk).transpose(1,2)
  q,k,v=sh(self.q(x)),sh(self.k(x)),sh(self.v(x));a=((q@k.transpose(-2,-1))/math.sqrt(self.dk)).softmax(-1);return self.o((a@v).transpose(1,2).reshape(b,t,d))

class Block(nn.Module):
 def __init__(self,d=128,h=4,ff=256):super().__init__();self.n1=nn.LayerNorm(d);self.att=SelfAttention(d,h);self.n2=nn.LayerNorm(d);self.up=LoRALinear(d,ff);self.down=LoRALinear(ff,d);self.drop=nn.Dropout(.1)
 def forward(self,x):x=x+self.att(self.n1(x));return x+self.drop(self.down(torch.nn.functional.gelu(self.up(self.n2(x)))))

class ChannelGate(nn.Module):
 def __init__(self,channels=4,hidden=24):super().__init__();self.net=nn.Sequential(nn.Linear(4,hidden),nn.GELU(),nn.Linear(hidden,1))
 def forward(self,x):
  mean=x.mean(-1);std=x.std(-1);rms=(x.square().mean(-1)+1e-8).sqrt();peak=x.abs().amax(-1);desc=torch.stack([mean,std,rms,peak],-1);weights=self.net(desc).squeeze(-1).softmax(1);return x*weights.unsqueeze(-1)*x.shape[1],weights

class MultiScaleEncoder(nn.Module):
 def __init__(self,channels=4,d=128,tokens=32):
  super().__init__();w=d//4;self.branches=nn.ModuleList([nn.Sequential(nn.Conv1d(channels,w,k,2,k//2),nn.BatchNorm1d(w),nn.GELU(),nn.Conv1d(w,w,7,2,3),nn.BatchNorm1d(w),nn.GELU(),nn.Conv1d(w,w,5,2,2),nn.BatchNorm1d(w),nn.GELU(),nn.AdaptiveAvgPool1d(tokens)) for k in (3,5,7,9)])
 def forward(self,x):return torch.cat([b(x) for b in self.branches],1).transpose(1,2)

class ExtrapolativeMixStyle1d(nn.Module):
 """Class-consistent cross-Source feature-style interpolation/extrapolation used only in training."""
 def __init__(self,p=0.,alpha=.1,extrapolation=0.):super().__init__();self.p=float(p);self.alpha=float(alpha);self.extrapolation=float(extrapolation)
 def forward(self,x,domains=None,labels=None):
  if not self.training or self.p<=0 or domains is None or labels is None or torch.rand((),device=x.device)>=self.p:return x
  target_indices=torch.where(labels<0)[0]
  if len(target_indices):
   source_indices=torch.where(labels>=0)[0]
   if not len(source_indices):return x
   target_pseudo=-labels[target_indices]-1;partners=[]
   for index in source_indices:
    matched=target_indices[target_pseudo==labels[index]];pool=matched if len(matched) else target_indices;partners.append(int(pool[torch.randint(len(pool),(1,),device=x.device)]))
   partner=torch.tensor(partners,device=x.device);mu=x.mean(-1,keepdim=True);sig=(x.var(-1,keepdim=True,unbiased=False)+1e-6).sqrt();z=(x-mu)/sig;out=x.clone()
   strength=min(1.,self.extrapolation if self.extrapolation>0 else 1.);s_mu=mu[source_indices];t_mu=mu[partner];s_sig=sig[source_indices];t_sig=sig[partner];mixed_mu=(1-strength)*s_mu+strength*t_mu;mixed_log_sig=(1-strength)*s_sig.log()+strength*t_sig.log();out[source_indices]=z[source_indices]*mixed_log_sig.clamp(-8,8).exp()+mixed_mu
   return out
  partners=[]
  for i in range(len(x)):
   candidates=torch.where((labels==labels[i])&(domains!=domains[i]))[0]
   partners.append(int(candidates[torch.randint(len(candidates),(1,),device=x.device)]) if len(candidates) else i)
  partner=torch.tensor(partners,device=x.device);mu=x.mean(-1,keepdim=True);sig=(x.var(-1,keepdim=True,unbiased=False)+1e-6).sqrt();z=(x-mu)/sig
  if self.extrapolation>0:
   low=(domains<=domains[partner]).view(-1,1,1);low_mu=torch.where(low,mu,mu[partner]);high_mu=torch.where(low,mu[partner],mu);low_sig=torch.where(low,sig,sig[partner]);high_sig=torch.where(low,sig[partner],sig)
   gamma=torch.rand((len(x),1,1),device=x.device)*self.extrapolation;mixed_mu=low_mu+gamma*(low_mu-high_mu);mixed_log_sig=low_sig.log()+gamma*(low_sig.log()-high_sig.log());mixed_sig=mixed_log_sig.clamp(-8,8).exp()
  else:
   beta=torch.distributions.Beta(self.alpha,self.alpha);lam=beta.sample((len(x),1,1)).to(x.device);mixed_mu=lam*mu+(1-lam)*mu[partner];mixed_sig=lam*sig+(1-lam)*sig[partner]
  return z*mixed_sig+mixed_mu

class SimpleCNNEncoder(nn.Module):
 """与ERM对比模型一致的单路CNN主干，同时保留局部token供FRKG使用。"""
 def __init__(self,channels=4,d=128,tokens=32,mixstyle_p=0.,mixstyle_alpha=.1,mixstyle_extrapolation=0.):
  super().__init__();self.net=nn.Sequential(nn.Conv1d(channels,64,9,2,4),nn.BatchNorm1d(64),nn.GELU(),nn.Conv1d(64,96,7,2,3),nn.BatchNorm1d(96),nn.GELU(),nn.Conv1d(96,d,5,2,2),nn.BatchNorm1d(d),nn.GELU(),nn.Conv1d(d,d,5,2,2),nn.BatchNorm1d(d),nn.GELU());self.mixstyle=ExtrapolativeMixStyle1d(mixstyle_p,mixstyle_alpha,mixstyle_extrapolation);self.pool=nn.AdaptiveAvgPool1d(tokens)
 def forward(self,x,domains=None,labels=None):return self.pool(self.mixstyle(self.net(x),domains,labels)).transpose(1,2)

class HierarchicalFRKGModel(nn.Module):
 def __init__(self,graph,variant="full",classes=None,d=128,tokens=32,layers=3,heads=4,top_k_feature=8,retrieval_temperature=.7,global_feature_residual=0.,encoder_type="multiscale",classification_mode="reason",max_reasoning_residual=.35,detach_reasoning_backbone=False,max_knowledge_residual=.35,class_mechanism_names=None,max_knowledge_logit_residual=0.,knowledge_blend=.1,knowledge_classifier_mode="shared_head",physics_retrieval=False,physics_speed_augment=0.,knowledge_gate_mode="learned",uncertainty_margin_threshold=.0359,uncertainty_temperature=.01,feature_mixstyle_p=0.,feature_mixstyle_alpha=.1,feature_mixstyle_extrapolation=0.):
  super().__init__();classes=int(graph.get("num_classes",5) if classes is None else classes);self.variant=variant;self.heads=heads;self.top_k_feature=max(1,int(top_k_feature));self.retrieval_temperature=float(retrieval_temperature);self.global_feature_residual=float(global_feature_residual);self.retrieval_progress=1.;self.names=graph["names_by_level"];self.f=len(self.names["evidence"]);self.p=len(self.names["phenomenon"]);self.m=len(self.names["mechanism"]);self.register_buffer("adj_fp",graph["adj_feature_phenomenon"].float());self.register_buffer("adj_pm",graph["adj_phenomenon_mechanism"].float())
  self.encoder_type=encoder_type;self.classification_mode=classification_mode;self.max_reasoning_residual=float(max_reasoning_residual);self.detach_reasoning_backbone=bool(detach_reasoning_backbone);self.max_knowledge_residual=float(max_knowledge_residual);self.max_knowledge_logit_residual=float(max_knowledge_logit_residual);self.knowledge_blend=float(max(0.,min(1.,knowledge_blend)));self.knowledge_classifier_mode=knowledge_classifier_mode;self.physics_retrieval=bool(physics_retrieval);self.physics_tokens=tokens;self.physics_speed_augment=float(max(0.,physics_speed_augment));self.knowledge_gate_mode=knowledge_gate_mode;self.uncertainty_margin_threshold=float(uncertainty_margin_threshold);self.uncertainty_temperature=float(max(1e-4,uncertainty_temperature))
  mechanism_index={name:i for i,name in enumerate(self.names["mechanism"])};mapped=[mechanism_index.get(name,-1) for name in (class_mechanism_names or [])];self.register_buffer("class_mechanism_indices",torch.tensor(mapped,dtype=torch.long),persistent=True)
  self.channel_gate=ChannelGate();self.encoder=SimpleCNNEncoder(4,d,tokens,feature_mixstyle_p,feature_mixstyle_alpha,feature_mixstyle_extrapolation) if encoder_type=="simple_cnn" else MultiScaleEncoder(4,d,tokens);self.cnn_out_norm=nn.LayerNorm(d);self.cls=nn.Parameter(torch.zeros(1,1,d));self.pos=nn.Parameter(torch.randn(1,tokens+1,d)*.02);self.blocks=nn.ModuleList([Block(d,heads,d*2) for _ in range(layers)]);self.norm=nn.LayerNorm(d)
  self.feature_nodes=nn.Parameter(torch.randn(self.f,d)*.02);self.phenomenon_nodes=nn.Parameter(torch.randn(self.p,d)*.02);self.mechanism_nodes=nn.Parameter(torch.randn(self.m,d)*.02)
  if self.variant=="dynamic_frkg":self.retrieval_q=LoRALinear(d,d);self.retrieval_k=LoRALinear(d,d)
  if self.physics_retrieval:self.physics_proj=nn.Conv1d(4,d,1);self.physics_norm=nn.LayerNorm(d);self.physics_gate=nn.Parameter(torch.tensor(0.))
  self.att_f=nn.MultiheadAttention(d,heads,batch_first=True);self.att_p=nn.MultiheadAttention(d,heads,batch_first=True);self.att_m=nn.MultiheadAttention(d,heads,batch_first=True);self.flat_att=nn.MultiheadAttention(d,heads,batch_first=True)
  self.nf=nn.LayerNorm(d);self.np=nn.LayerNorm(d);self.nm=nn.LayerNorm(d);self.signal_to_reason=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.LayerNorm(d));self.knowledge_gate=nn.Sequential(nn.Linear(d*2,32),nn.GELU(),nn.Linear(32,1));nn.init.constant_(self.knowledge_gate[-1].bias,-2.0);self.knowledge_logit_gate=nn.Sequential(nn.Linear(d*2,32),nn.GELU(),nn.Linear(32,1));nn.init.constant_(self.knowledge_logit_gate[-1].bias,-2.0);self.knowledge_blend_gate=nn.Sequential(nn.Linear(d*2,32),nn.GELU(),nn.Linear(32,1));nn.init.constant_(self.knowledge_blend_gate[-1].bias,-2.0);self.classifier=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Dropout(.3),nn.Linear(d,classes));self.cnn_classifier=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Dropout(.3),nn.Linear(d,classes));self.reasoning_gate=nn.Sequential(nn.Linear(d*2,32),nn.GELU(),nn.Linear(32,1));nn.init.constant_(self.reasoning_gate[-1].bias,-3.0);self.path_f=nn.Linear(d,self.f);self.path_p=nn.Linear(d,self.p);self.path_m=nn.Linear(d,self.m)
  self.prototype_log_scale=nn.Parameter(torch.tensor(math.log(5.0)))
 def attend(self,query,nodes,module,prior=None):
  b=len(query);kv=nodes.unsqueeze(0).expand(b,-1,-1)
  if prior is not None:kv=kv*(1+prior.unsqueeze(-1))
  out,w=module(query,kv,kv,need_weights=True,average_attn_weights=True);return out,w
 def attend_dynamic(self,query,nodes,module,mask,prior=None):
  b=len(query);kv=nodes.unsqueeze(0).expand(b,-1,-1)
  if prior is not None:kv=kv*(1+prior.unsqueeze(-1))
  # key_padding_mask=True表示该节点不进入当前样本的子图。
  out,w=module(query,kv,kv,key_padding_mask=~mask.bool(),need_weights=True,average_attn_weights=True);return out,w
 def set_retrieval_progress(self,progress):self.retrieval_progress=float(max(0.,min(1.,progress)))
 def retrieve_feature_subgraph(self,signal_tokens):
  # 每个局部Signal Token查询Feature节点，随后聚合为样本级检索分数。
  q=torch.nn.functional.normalize(self.retrieval_q(signal_tokens),dim=-1)
  k=torch.nn.functional.normalize(self.retrieval_k(self.feature_nodes),dim=-1)
  token_scores=torch.einsum("btd,fd->btf",q,k)/max(self.retrieval_temperature,1e-4)
  logits=token_scores.amax(1);probs=logits.softmax(-1);target=min(self.top_k_feature,self.f);topk=max(target,int(round(self.f-(self.f-target)*self.retrieval_progress)))
  indices=logits.topk(topk,dim=1).indices;hard=torch.zeros_like(probs).scatter_(1,indices,1.)
  # 直通门控：前向仅使用Top-K，反向仍允许检索概率获得梯度。
  gate=hard+probs-probs.detach();return logits,probs,hard.bool(),gate,indices,token_scores,topk
 def forward(self,x,domains=None,labels=None):
  x,channel_weights=self.channel_gate(x);tokens=self.encoder(x,domains,labels) if self.encoder_type=="simple_cnn" else self.encoder(x);physics_tokens=None
  if self.physics_retrieval:
   spectrum=torch.log1p(torch.fft.rfft(x,dim=-1).abs());spectrum=(spectrum-spectrum.mean(-1,keepdim=True))/spectrum.std(-1,keepdim=True).clamp_min(1e-6)
   if self.training and self.physics_speed_augment>0:
    n=spectrum.shape[-1];factor=1+(torch.rand((),device=x.device)*2-1)*self.physics_speed_augment;m=max(16,int(round(n/float(factor))));spectrum=torch.nn.functional.interpolate(spectrum,size=m,mode="linear",align_corners=False)
    if m>n:spectrum=spectrum[...,(m-n)//2:(m-n)//2+n]
    elif m<n:
     pad=n-m;spectrum=torch.nn.functional.pad(spectrum,(pad//2,pad-pad//2),mode="reflect")
   spectrum=torch.nn.functional.adaptive_avg_pool1d(spectrum,self.physics_tokens);physics_tokens=self.physics_norm(self.physics_proj(spectrum).transpose(1,2))
  z_cnn=self.cnn_out_norm(tokens.mean(1));reason_tokens=tokens.detach() if self.detach_reasoning_backbone else tokens;seq=torch.cat([self.cls.expand(len(x),-1,-1),reason_tokens],1)+self.pos
  for block in self.blocks:seq=block(seq)
  seq=self.norm(seq);z_signal=seq[:,0];signal_tokens=seq[:,1:]
  base_reason=self.signal_to_reason(z_signal);graph_reason=base_reason
  if self.variant=="no_frkg":
   z_reason=base_reason;knowledge_residual_scale=base_reason.new_zeros((len(x),1));af=z_reason.new_zeros((len(x),self.f));ap=z_reason.new_zeros((len(x),self.p));am=z_reason.new_zeros((len(x),self.m));zf=zp=zm=z_reason[:,None]
  elif self.variant=="flat_frkg":
   all_nodes=torch.cat([self.feature_nodes,self.phenomenon_nodes,self.mechanism_nodes]);flat,w=self.attend(signal_tokens,all_nodes,self.flat_att);z_reason=self.nm(flat.mean(1));scores=w.mean(1);af,ap,am=torch.split(scores,[self.f,self.p,self.m],1);zf=zp=zm=flat
  elif self.variant=="dynamic_frkg":
   graph_signal_tokens=signal_tokens if physics_tokens is None else signal_tokens+torch.sigmoid(self.physics_gate)*physics_tokens
   retrieval_logits,retrieval_probs,feature_mask,feature_gate,retrieved_indices,token_node_scores,retrieval_active_k=self.retrieve_feature_subgraph(graph_signal_tokens)
   # Feature层只访问当前样本检索到的Top-K节点，并通过soft gate保持可微。
   feature_kv=self.feature_nodes.unsqueeze(0).expand(len(x),-1,-1)*(1+.5*feature_gate.unsqueeze(-1))
   local_zf,wf=self.att_f(graph_signal_tokens,feature_kv,feature_kv,key_padding_mask=~feature_mask,need_weights=True,average_attn_weights=True)
   global_zf,_=self.att_f(graph_signal_tokens,self.feature_nodes.unsqueeze(0).expand(len(x),-1,-1),self.feature_nodes.unsqueeze(0).expand(len(x),-1,-1),need_weights=False)
   zf=(1-self.global_feature_residual)*local_zf+self.global_feature_residual*global_zf;zf=self.nf(zf+graph_signal_tokens);af=wf.mean(1)
   # 仅扩展Top-K Feature在Source-only FRKG中的一跳/两跳邻居。
   phenomenon_mask=(feature_mask.float()@(self.adj_fp>0).float())>0
   phenomenon_mask=phenomenon_mask|(~phenomenon_mask.any(1,keepdim=True))
   prior_p=af@self.adj_fp;prior_p=prior_p/prior_p.amax(1,keepdim=True).clamp_min(1e-8)
   zp,wp=self.attend_dynamic(zf,self.phenomenon_nodes,self.att_p,phenomenon_mask,prior_p);zp=self.np(zp+zf);ap=wp.mean(1)
   mechanism_mask=(phenomenon_mask.float()@(self.adj_pm>0).float())>0
   mechanism_mask=mechanism_mask|(~mechanism_mask.any(1,keepdim=True))
   prior_m=ap@self.adj_pm;prior_m=prior_m/prior_m.amax(1,keepdim=True).clamp_min(1e-8)
   zm,wm=self.attend_dynamic(zp,self.mechanism_nodes,self.att_m,mechanism_mask,prior_m);zm=self.nm(zm+zp);am=wm.mean(1);z_reason=zm.mean(1)
  else:
   zf,wf=self.attend(signal_tokens,self.feature_nodes,self.att_f);zf=self.nf(zf+signal_tokens);af=wf.mean(1)
   prior_p=af@self.adj_fp;prior_p=prior_p/prior_p.amax(1,keepdim=True).clamp_min(1e-8);zp,wp=self.attend(zf,self.phenomenon_nodes,self.att_p,prior_p);zp=self.np(zp+zf);ap=wp.mean(1)
   prior_m=ap@self.adj_pm;prior_m=prior_m/prior_m.amax(1,keepdim=True).clamp_min(1e-8);zm,wm=self.attend(zp,self.mechanism_nodes,self.att_m,prior_m);zm=self.nm(zm+zp);am=wm.mean(1);z_reason=zm.mean(1)
  if self.variant!="no_frkg":
   graph_reason=z_reason;knowledge_residual_scale=torch.sigmoid(self.knowledge_gate(torch.cat([base_reason,graph_reason],1)))*self.max_knowledge_residual;z_reason=base_reason+knowledge_residual_scale*(graph_reason-base_reason)
  z_reason=torch.nn.functional.normalize(z_reason,dim=1);base_reason_normalized=torch.nn.functional.normalize(base_reason,dim=1);base_reason_logits=self.classifier(base_reason_normalized);mechanism_path_logits=self.path_m(zm.mean(1));reason_logits=base_reason_logits;graph_reason_logits=base_reason_logits;knowledge_logit_scale=base_reason_logits.new_zeros((len(x),1));knowledge_blend_scale=base_reason_logits.new_zeros((len(x),1))
  if self.variant!="no_frkg":
   graph_normalized=torch.nn.functional.normalize(graph_reason,dim=1)
   if self.knowledge_classifier_mode=="prototype" and len(self.class_mechanism_indices)==base_reason_logits.shape[1] and bool((self.class_mechanism_indices>=0).all()):
    prototypes=torch.nn.functional.normalize(self.mechanism_nodes[self.class_mechanism_indices],dim=1);graph_reason_logits=(graph_normalized@prototypes.T)*self.prototype_log_scale.exp().clamp(max=30.)
   elif self.knowledge_classifier_mode=="mechanism_attention" and len(self.class_mechanism_indices)==base_reason_logits.shape[1] and bool((self.class_mechanism_indices>=0).all()):
    class_attention=am[:,self.class_mechanism_indices].clamp_min(1e-8);class_attention=class_attention/class_attention.sum(1,keepdim=True).clamp_min(1e-8);graph_reason_logits=class_attention.log()*self.prototype_log_scale.exp().clamp(max=10.)
   else:graph_reason_logits=self.classifier(graph_normalized)
   if self.knowledge_gate_mode=="uncertainty":
    base_prob=base_reason_logits.softmax(1);top2=base_prob.topk(2,dim=1).values;base_margin=(top2[:,0]-top2[:,1]).unsqueeze(1);knowledge_blend_scale=torch.sigmoid((self.uncertainty_margin_threshold-base_margin)/self.uncertainty_temperature)*self.knowledge_blend
   else:knowledge_blend_scale=torch.sigmoid(self.knowledge_blend_gate(torch.cat([base_reason,graph_reason],1)))*self.knowledge_blend
   reason_logits=(1-knowledge_blend_scale)*base_reason_logits+knowledge_blend_scale*graph_reason_logits
  cnn_logits=self.cnn_classifier(z_cnn)
  reasoning_residual_scale=torch.sigmoid(self.reasoning_gate(torch.cat([z_cnn,z_reason],1)))*self.max_reasoning_residual
  logits=cnn_logits if self.classification_mode=="cnn_only" else cnn_logits+reasoning_residual_scale*reason_logits if self.classification_mode=="cnn_residual_reason" else reason_logits
  if self.variant!="dynamic_frkg":
   retrieval_logits=af.clamp_min(1e-8).log();retrieval_probs=af/(af.sum(1,keepdim=True).clamp_min(1e-8));feature_mask=af.new_ones(af.shape,dtype=torch.bool);retrieved_indices=af.topk(min(self.top_k_feature,self.f),dim=1).indices;token_node_scores=wf if self.variant not in ("no_frkg","flat_frkg") else af[:,None,:];retrieval_active_k=self.f
  evidence_logits=self.path_f(zf.mean(1))+retrieval_logits if self.variant=="dynamic_frkg" else self.path_f(zf.mean(1))
  return{"logits":logits,"cnn_logits":cnn_logits,"base_reason_logits":base_reason_logits,"graph_reason_logits":graph_reason_logits,"reason_logits":reason_logits,"reasoning_residual_scale":reasoning_residual_scale,"knowledge_blend_scale":knowledge_blend_scale,"knowledge_logit_scale":knowledge_logit_scale,"z_signal":z_signal,"z_reason":z_reason,"z_graph_reason":torch.nn.functional.normalize(graph_reason,dim=1),"signal_tokens":signal_tokens,"channel_weights":channel_weights,"attention_feature":af,"attention_phenomenon":ap,"attention_mechanism":am,"retrieval_logits":retrieval_logits,"retrieval_probabilities":retrieval_probs,"retrieved_feature_mask":feature_mask,"retrieved_feature_indices":retrieved_indices,"retrieval_active_k":retrieval_active_k,"token_feature_scores":token_node_scores,"path_logits":{"evidence":evidence_logits,"phenomenon":self.path_p(zp.mean(1)),"mechanism":mechanism_path_logits},"feature_nodes":self.feature_nodes,"phenomenon_nodes":self.phenomenon_nodes,"mechanism_nodes":self.mechanism_nodes}

def metrics(true,pred,faults):
 n=len(faults);cm=np.zeros((n,n),int)
 for a,b in zip(true,pred):cm[int(a),int(b)]+=1
 ps=[];rs=[];fs=[]
 for i in range(n):
  tp=cm[i,i];fp=cm[:,i].sum()-tp;fn=cm[i].sum()-tp;p=tp/(tp+fp) if tp+fp else 0.;r=tp/(tp+fn) if tp+fn else 0.;f=2*p*r/(p+r) if p+r else 0.;ps.append(p);rs.append(r);fs.append(f)
 return{"accuracy":float(np.trace(cm)/max(cm.sum(),1)),"macro_precision":float(np.mean(ps)),"macro_recall":float(np.mean(rs)),"macro_f1":float(np.mean(fs)),"confusion_matrix":cm.tolist(),"per_class":[{"code":faults[i][0],"precision":ps[i],"recall":rs[i],"f1":fs[i],"support":int(cm[i].sum())} for i in range(n)]}
