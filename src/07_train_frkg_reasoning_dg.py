from __future__ import annotations
import argparse,csv,importlib,json,pickle,random,time
from collections import defaultdict
import numpy as np,torch
from torch import nn
from torch.utils.data import DataLoader,Dataset,Sampler
cfg=importlib.import_module("00_frkg_config");core=importlib.import_module("06_frkg_reasoning_core")

def _numpy_frombuffer_compat(buf,dtype,shape,order,axis_order=None):
 array=np.frombuffer(buf,dtype=dtype)
 if order=="K" and axis_order is not None:return array.reshape(shape,order="C").transpose(axis_order)
 return array.reshape(shape,order=order)

class NumpyCompatUnpickler(pickle.Unpickler):
 def find_class(self,module,name):
  if module in ("numpy._core.numeric","numpy.core.numeric") and name=="_frombuffer":return _numpy_frombuffer_compat
  return super().find_class(module,name)

def load_arrays(split,conditions,repeats):
 xs=[];ys=[];meta=[]
 for condition in conditions:
  for repeat in repeats:
   for label,(code,name) in enumerate(cfg.FAULTS):
    p=cfg.processed_path(code,name,condition,split,repeat)
    if not p.exists():raise FileNotFoundError(p)
    with p.open("rb") as f:x=np.asarray(NumpyCompatUnpickler(f).load(),np.float32)
    if x.ndim!=3 or x.shape[1:]!=(cfg.INPUT_CHANNELS,cfg.WINDOW_SIZE):raise ValueError(f"应为[N,{cfg.INPUT_CHANNELS},{cfg.WINDOW_SIZE}]，实际{x.shape}: {p}")
    xs.append(x);ys.extend([label]*len(x));meta.extend([(condition,repeat,label,i) for i in range(len(x))])
 return np.concatenate(xs),np.asarray(ys,np.int64),meta

def structured_targets(sources,repeat,graph,variant=""):
 targets={};sizes={level:len(graph["names_by_level"][level]) for level in cfg.LEVELS};local={level:{n:i for i,n in enumerate(graph["names_by_level"][level])} for level in cfg.LEVELS}
 for condition in sources:
  p=cfg.ARTIFACT_ROOT/"structured"/variant/f"{condition}_{repeat}"/"train_structured.jsonl" if variant else cfg.ARTIFACT_ROOT/"structured"/f"{condition}_{repeat}"/"train_structured.jsonl"
  if not p.exists():raise FileNotFoundError(p)
  for r in (json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()):
   vectors={level:torch.zeros(sizes[level]) for level in cfg.LEVELS}
   for level in cfg.LEVELS:
    for node in r["nodes"][level]:
     if node in local[level]:vectors[level][local[level][node]]=1
   targets[(condition,repeat,int(r["class_index"]),int(r["source_index"]))]=vectors
 return targets,sizes

def signal_only_targets(x,meta,graph):
 """Create evidence supervision from vibration values only; class labels never select nodes or thresholds."""
 sizes={level:len(graph["names_by_level"][level]) for level in cfg.LEVELS};evidence_index={n:i for i,n in enumerate(graph["names_by_level"]["evidence"])}
 feature_names=("kurtosis","crest","p2p","transient_density","segment_rms_cv","envelope_cv")
 values={name:np.empty(len(x),np.float32) for name in feature_names}
 chunk=512
 for start in range(0,len(x),chunk):
  raw=np.asarray(x[start:start+chunk],np.float32);centered=raw-raw.mean(2,keepdims=True);scale=centered.std(2,keepdims=True).clip(1e-6);z=centered/scale;absolute=np.abs(z)
  values["kurtosis"][start:start+len(raw)]=(z**4).mean(2).mean(1)
  values["crest"][start:start+len(raw)]=absolute.max(2).mean(1)
  values["p2p"][start:start+len(raw)]=(z.max(2)-z.min(2)).mean(1)
  values["transient_density"][start:start+len(raw)]=(absolute>3.).mean((1,2))
  segment_rms=np.sqrt((z.reshape(len(raw),z.shape[1],8,-1)**2).mean(3));values["segment_rms_cv"][start:start+len(raw)]=(segment_rms.std(2)/(segment_rms.mean(2)+1e-6)).mean(1)
  values["envelope_cv"][start:start+len(raw)]=(absolute.std(2)/(absolute.mean(2)+1e-6)).mean(1)
 thresholds={name:float(np.quantile(v,.67)) for name,v in values.items()}
 rules=(
  ("kurtosis_high",lambda i:values["kurtosis"][i]>=thresholds["kurtosis"]),
  ("impulsive_event",lambda i:values["crest"][i]>=thresholds["crest"] or values["transient_density"][i]>=thresholds["transient_density"]),
  ("peak_high",lambda i:values["crest"][i]>=thresholds["crest"]),
  ("p2p_high",lambda i:values["p2p"][i]>=thresholds["p2p"]),
  ("nonstationarity",lambda i:values["segment_rms_cv"][i]>=thresholds["segment_rms_cv"]),
  ("amplitude_modulation",lambda i:values["envelope_cv"][i]>=thresholds["envelope_cv"]),
 )
 targets={};counts={name:0 for name,_ in rules};counts["weak_time_domain_evidence"]=0
 for i,key in enumerate(meta):
  vectors={level:torch.zeros(sizes[level]) for level in cfg.LEVELS};selected=[]
  for name,active in rules:
   if name in evidence_index and active(i):vectors["evidence"][evidence_index[name]]=1;selected.append(name);counts[name]+=1
  if not selected and "weak_time_domain_evidence" in evidence_index:vectors["evidence"][evidence_index["weak_time_domain_evidence"]]=1;counts["weak_time_domain_evidence"]+=1
  targets[key]=vectors
 audit={"mode":"signal_only","uses_class_labels_for_reasoning":False,"threshold_source":"unlabeled combined Source train signals","quantile":.67,"thresholds":thresholds,"active_node_counts":counts,"samples":len(x)}
 return targets,sizes,audit

def normalize_signal(x,mean,std,mode):
 if mode=="window_channel_zscore":
  center=x.mean(1,keepdims=True);scale=x.std(1,keepdims=True)
  return (x-center)/np.maximum(scale,1e-6)
 if mode=="window_global_rms":
  centered=x-x.mean(1,keepdims=True);scale=np.sqrt(np.mean(centered*centered))
  return centered/max(float(scale),1e-6)
 return (x-mean)/std

class Data(Dataset):
 def __init__(self,x,y,meta,mean,std,targets=None,sizes=None,augment=False,normalization="source_zscore",amplitude_scale_min=.92,amplitude_scale_max=1.08):self.x=x;self.y=y;self.meta=meta;self.mean=mean[:,None];self.std=std[:,None];self.targets=targets or{};self.sizes=sizes or {x:1 for x in cfg.LEVELS};self.augment=augment;self.normalization=normalization;self.amplitude_scale_min=float(amplitude_scale_min);self.amplitude_scale_max=float(amplitude_scale_max)
 def __len__(self):return len(self.x)
 def __getitem__(self,i):
  x=normalize_signal(self.x[i],self.mean,self.std,self.normalization)
  if self.augment:
   amplitude=float(np.exp(np.random.uniform(np.log(self.amplitude_scale_min),np.log(self.amplitude_scale_max))));x=np.roll(x,np.random.randint(-96,97),axis=1)*amplitude;x=x*np.random.uniform(.88,1.12,size=(4,1)).astype(np.float32)
   if np.random.rand()<.5:x=x+np.random.normal(0,.015,size=x.shape).astype(np.float32)
  key=self.meta[i];target=self.targets.get(key);empty={level:torch.zeros(self.sizes[level]) for level in cfg.LEVELS}
  return{"signal":torch.from_numpy(np.asarray(x,np.float32)),"label":int(self.y[i]),"condition":key[0],"targets":target or empty,"reason_mask":target is not None and any(bool(target[level].sum()>0) for level in cfg.LEVELS)}

class DomainClassBalancedSampler(Sampler):
 def __init__(self,meta,batch_size,seed=42):
  self.groups=defaultdict(list);self.seed=seed;self.batch_size=batch_size;self.epoch=0
  for i,(condition,_,label,_) in enumerate(meta):self.groups[(condition,label)].append(i)
  self.keys=sorted(self.groups);self.per=max(1,batch_size//len(self.keys));self.steps=max(1,len(meta)//(self.per*len(self.keys)))
 def __len__(self):return self.steps
 def __iter__(self):
  rng=random.Random(self.seed+self.epoch);self.epoch+=1
  for _ in range(self.steps):
   batch=[]
   for key in self.keys:
    group=self.groups[key];batch += rng.sample(group,self.per) if len(group)>=self.per else [rng.choice(group) for _ in range(self.per)]
   rng.shuffle(batch);yield batch

def invariance_loss(z,labels,domains,margin=.25):
 class_centers=[];align=[]
 for label in labels.unique():
  centers=[]
  for domain in domains.unique():
   mask=(labels==label)&(domains==domain)
   if mask.any():centers.append(nn.functional.normalize(z[mask].mean(0),dim=0))
  if len(centers)>=2:
   align += [1-(centers[i]*centers[j]).sum() for i in range(len(centers)) for j in range(i+1,len(centers))]
  if centers:class_centers.append(nn.functional.normalize(torch.stack(centers).mean(0),dim=0))
 separation=[]
 for i in range(len(class_centers)):
  for j in range(i+1,len(class_centers)):separation.append(torch.relu((class_centers[i]*class_centers[j]).sum()-margin))
 zero=z.new_zeros(());return (torch.stack(align).mean() if align else zero)+(torch.stack(separation).mean() if separation else zero)

def cross_domain_supervised_contrastive(z,labels,domains,temperature=.15):
 """Pull together same-fault samples from different Source domains and repel other faults."""
 z=nn.functional.normalize(z,dim=1);sim=(z@z.T)/temperature;n=len(z);eye=torch.eye(n,dtype=torch.bool,device=z.device)
 valid=~eye;positive=(labels[:,None]==labels[None,:])&(domains[:,None]!=domains[None,:])&valid
 logits=sim.masked_fill(~valid,-1e9);log_prob=logits-torch.logsumexp(logits,dim=1,keepdim=True);count=positive.sum(1);anchors=count>0
 return (-(log_prob*positive).sum(1)[anchors]/count[anchors]).mean() if anchors.any() else z.new_zeros(())

def subgraph_consistency_loss(probs,labels,domains):
 # 同类跨Source工况的检索分布应一致；只使用Source batch，不访问Target。
 losses=[];eps=1e-8
 for label in labels.unique():
  centers=[]
  for domain in domains.unique():
   mask=(labels==label)&(domains==domain)
   if mask.any():centers.append(probs[mask].mean(0).clamp_min(eps))
  for i in range(len(centers)):
   for j in range(i+1,len(centers)):
    p=centers[i]/centers[i].sum();q=centers[j]/centers[j].sum();m=.5*(p+q)
    losses.append(.5*((p*(p.log()-m.log())).sum()+(q*(q.log()-m.log())).sum()))
 return torch.stack(losses).mean() if losses else probs.new_zeros(())

def retrieval_regularization(probs,labels,domains,margin=.30):
 consistency=subgraph_consistency_loss(probs,labels,domains);eps=1e-8;centers=[]
 for label in labels.unique():
  mask=labels==label
  if mask.any():centers.append(nn.functional.normalize(probs[mask].mean(0),dim=0))
 separation=[]
 for i in range(len(centers)):
  for j in range(i+1,len(centers)):separation.append(torch.relu((centers[i]*centers[j]).sum()-margin))
 separation=torch.stack(separation).mean() if separation else probs.new_zeros(())
 mean_prob=probs.mean(0).clamp_min(eps);mean_prob=mean_prob/mean_prob.sum();entropy_mean=-(mean_prob*mean_prob.log()).sum()
 diversity=probs.new_tensor(np.log(probs.shape[1]))-entropy_mean
 sample_prob=probs.clamp_min(eps);sparsity=-(sample_prob*sample_prob.log()).sum(1).mean()
 return consistency,separation,diversity,sparsity

def signal_mixstyle(x,domains,p=.5,alpha=.1):
 """仅在Source训练批内混合每通道均值/方差，弱化转速相关幅值风格。"""
 if p<=0 or torch.rand((),device=x.device)>=p:return x
 mu=x.mean(-1,keepdim=True);sig=(x.var(-1,keepdim=True,unbiased=False)+1e-6).sqrt();z=(x-mu)/sig
 perm=torch.randperm(len(x),device=x.device)
 if len(x)>1:
  same=domains[perm]==domains
  if same.any():perm[same]=torch.roll(perm,1)[same]
 beta=torch.distributions.Beta(alpha,alpha);lam=beta.sample((len(x),1,1)).to(x.device)
 return z*(lam*sig+(1-lam)*sig[perm])+(lam*mu+(1-lam)*mu[perm])

def random_speed_warp(x,max_delta):
 if max_delta<=0:return x
 factor=1+float((torch.rand((),device=x.device)*2-1)*max_delta);return fixed_speed_warp(x,factor)

def fixed_speed_warp(x,factor):
 n=x.shape[-1];m=max(16,int(round(n/factor)));y=nn.functional.interpolate(x,size=m,mode="linear",align_corners=False)
 if m>n:return y[...,(m-n)//2:(m-n)//2+n]
 pad=n-m;return nn.functional.pad(y,(pad//2,pad-pad//2),mode="reflect")

def canonical_speed_warp(x,conditions,reference_rpm):
 if reference_rpm<=0:return x
 out=x.clone()
 for condition in sorted(set(conditions)):
  indices=[i for i,value in enumerate(conditions) if value==condition];out[indices]=fixed_speed_warp(x[indices],reference_rpm/cfg.CONDITION_RPM[condition])
 return out

def evaluate(model,loader,device,rpm_reference=0.):
 old_progress=getattr(model,"retrieval_progress",1.);model.set_retrieval_progress(1.);model.eval();true=[];pred=[];nll_sum=0.;count=0
 with torch.no_grad():
  for b in loader:
   labels=b["label"].to(device);signal=canonical_speed_warp(b["signal"].to(device),b["condition"],rpm_reference);out=model(signal);true+=labels.cpu().tolist();pred+=out["logits"].argmax(1).cpu().tolist();nll_sum+=float(nn.functional.cross_entropy(out["logits"],labels,reduction="sum"));count+=len(labels)
 model.set_retrieval_progress(old_progress);metrics=core.metrics(true,pred,cfg.FAULTS);metrics["nll"]=nll_sum/max(count,1);return metrics

def main():
 ap=argparse.ArgumentParser(description="训练FRKG_V2严格层级推理瓶颈")
 ap.add_argument("--source-conditions",nargs="+",default=["S1","S2"],choices=cfg.CONDITIONS);
 ap.add_argument("--target-condition",default="S3",choices=cfg.CONDITIONS);
 ap.add_argument("--graph-name",default="S1_S2_to_S3");
 ap.add_argument("--run-name",default="S1_S2_to_S3_dynamic");
 ap.add_argument("--variant",choices=["full","dynamic_frkg","hybrid_cnn_frkg","no_frkg","reason_no_frkg","flat_frkg","no_ri","no_reason","no_path","feature_invariance"],default="full");
 ap.add_argument("--hybrid-graph-mode",choices=["no_frkg","full","dynamic_frkg"],default="dynamic_frkg");
 ap.add_argument("--hybrid-final-mode",choices=["cnn_residual_reason","reason"],default="reason",help="最终分类模式；reason使分类直接依赖FRKG推理表征")
 ap.add_argument("--knowledge-classifier-mode",choices=["shared_head","prototype","mechanism_attention"],default="shared_head")
 ap.add_argument("--knowledge-gate-mode",choices=["learned","uncertainty"],default="learned");ap.add_argument("--uncertainty-margin-threshold",type=float,default=.0359);ap.add_argument("--uncertainty-temperature",type=float,default=.01)
 ap.add_argument("--physics-retrieval",action="store_true")
 ap.add_argument("--physics-speed-augment",type=float,default=0.)
 ap.add_argument("--graph-speed-warp",type=float,default=0.)
 ap.add_argument("--rpm-reference",type=float,default=0.,help="Deterministically map every Source condition to this RPM before residual random warping")
 ap.add_argument("--amplitude-scale-min",type=float,default=.92)
 ap.add_argument("--amplitude-scale-max",type=float,default=1.08)
 ap.add_argument("--hard-example-gamma",type=float,default=0.,help="Source-only low-confidence weighting strength")
 ap.add_argument("--class-dro-eta",type=float,default=0.,help="Source-only class GroupDRO update rate; 0 disables it")
 ap.add_argument("--train-repeats",nargs="+",default=["R01"]);
 ap.add_argument("--val-repeats",nargs="+",default=[]);
 ap.add_argument("--reason-repeat",default="R01");
 ap.add_argument("--structured-variant",default="");
 ap.add_argument("--reasoning-supervision",choices=["structured","signal_only","none"],default="structured",help="structured loads Source CoT; signal_only derives evidence nodes from Source signals; none never loads reasoning targets")
 ap.add_argument("--epochs",type=int,default=50);
 ap.add_argument("--hybrid-stage1-epochs",type=int,default=0);
 ap.add_argument("--batch-size",type=int,default=64);
 ap.add_argument("--lr",type=float,default=2e-4);
 ap.add_argument("--seed",type=int,default=42);
 ap.add_argument("--disable-lora",action="store_true");
 ap.add_argument("--lambda-reason",type=float,default=.2);
 ap.add_argument("--lambda-path",type=float,default=.2);
 ap.add_argument("--lambda-ri",type=float,default=.1);
 ap.add_argument("--lambda-graph-contrast",type=float,default=0.);
 ap.add_argument("--lambda-retrieval-target",type=float,default=0.);
 ap.add_argument("--lambda-subgraph",type=float,default=.05);ap.add_argument("--lambda-retrieval-separation",type=float,default=.05);ap.add_argument("--lambda-retrieval-diversity",type=float,default=.05);ap.add_argument("--lambda-retrieval-sparsity",type=float,default=.002);ap.add_argument("--lambda-branch",type=float,default=.15);ap.add_argument("--top-k-feature",type=int,default=8);ap.add_argument("--retrieval-temperature",type=float,default=.7);ap.add_argument("--retrieval-warmup-fraction",type=float,default=.2);ap.add_argument("--global-feature-residual",type=float,default=.15);ap.add_argument("--max-reasoning-residual",type=float,default=.35);ap.add_argument("--max-knowledge-residual",type=float,default=.35);ap.add_argument("--max-knowledge-logit-residual",type=float,default=0.);ap.add_argument("--knowledge-blend",type=float,default=.1);ap.add_argument("--init-run",default="");ap.add_argument("--freeze-base-reasoning",action="store_true");ap.add_argument("--normalization",choices=["source_zscore","window_channel_zscore","window_global_rms"],default="source_zscore");ap.add_argument("--signal-mixstyle",action="store_true");ap.add_argument("--mixstyle-p",type=float,default=.5);ap.add_argument("--mixstyle-alpha",type=float,default=.1);ap.add_argument("--feature-mixstyle-p",type=float,default=0.);ap.add_argument("--feature-mixstyle-alpha",type=float,default=.1);ap.add_argument("--feature-mixstyle-extrapolation",type=float,default=0.);a=ap.parse_args()
 sources=sorted(set(a.source_conditions))
 if a.amplitude_scale_min<=0 or a.amplitude_scale_max<a.amplitude_scale_min:raise ValueError("amplitude scale range must satisfy 0 < min <= max")
 if a.class_dro_eta<0:raise ValueError("class DRO eta must be non-negative")
 if not 0<=a.feature_mixstyle_p<=1 or a.feature_mixstyle_extrapolation<0:raise ValueError("invalid feature MixStyle settings")
 if a.target_condition in sources:raise ValueError("Source-only违规：Target进入Source")
 graph_dir=cfg.ARTIFACT_ROOT/"graphs"/a.graph_name;gc=json.loads((graph_dir/"graph_config.json").read_text(encoding="utf-8"));graph=torch.load(graph_dir/"graph.pt",map_location="cpu",weights_only=False)
 if sorted(gc["source_conditions"])!=sources or gc["target_condition"]!=a.target_condition or gc.get("target_data_used"):raise RuntimeError("训练配置与Source-only图不一致")
 if a.reasoning_supervision=="signal_only" and (gc.get("label_derived_reasoning_used",gc.get("graph_type")=="llm") or gc.get("graph_type")!="expert"):raise RuntimeError("signal_only严格模式只接受不读取样本推理链的expert图；请用05_构建SourceOnly_FRKG.py --graph-type expert构建新图")
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed);train_x,train_y,train_meta=load_arrays("train",sources,a.train_repeats);val_repeats=a.val_repeats or a.train_repeats;val_x,val_y,val_meta=load_arrays("test",sources,val_repeats)
 total=train_x.sum((0,2),dtype=np.float64);sq=(train_x*train_x).sum((0,2),dtype=np.float64);count=train_x.shape[0]*train_x.shape[2];mean=(total/count).astype(np.float32);std=np.sqrt(np.maximum(sq/count-mean*mean,1e-12)).astype(np.float32)
 if a.reasoning_supervision=="signal_only":targets,sizes,reasoning_audit=signal_only_targets(train_x,train_meta,graph)
 elif a.reasoning_supervision=="none":targets={};sizes={level:len(graph["names_by_level"][level]) for level in cfg.LEVELS};reasoning_audit={"mode":"none","uses_class_labels_for_reasoning":False,"source_reasoning_loaded":False}
 else:targets,sizes=structured_targets(sources,a.reason_repeat,graph,a.structured_variant);reasoning_audit={"mode":"structured","uses_class_labels_for_reasoning":True,"warning":"legacy CoT targets contain Source-label-derived phenomenon/mechanism supervision"}
 reasoning_conditions_loaded=sorted({key[0] for key in targets})
 if a.target_condition in reasoning_conditions_loaded:raise RuntimeError("Target reasoning leakage: target condition appears in loaded reasoning targets")
 if a.reasoning_supervision=="none":
  if reasoning_conditions_loaded:raise RuntimeError("reasoning-supervision=none must not load reasoning targets")
 elif reasoning_conditions_loaded!=sources:raise RuntimeError(f"Reasoning conditions must exactly match Source conditions: expected={sources}, loaded={reasoning_conditions_loaded}")
 reasoning_audit.update({"reasoning_conditions_loaded":reasoning_conditions_loaded,"target_condition_masked":a.target_condition,"target_reasoning_loaded":False,"target_labels_available_to_model":False})
 train_ds=Data(train_x,train_y,train_meta,mean,std,targets,sizes,True,a.normalization,a.amplitude_scale_min,a.amplitude_scale_max);val_ds=Data(val_x,val_y,val_meta,mean,std,sizes=sizes,normalization=a.normalization);sampler=DomainClassBalancedSampler(train_meta,a.batch_size);train_loader=DataLoader(train_ds,batch_sampler=sampler);val_loader=DataLoader(val_ds,a.batch_size,shuffle=False)
 model_variant=a.hybrid_graph_mode if a.variant=="hybrid_cnn_frkg" else "no_frkg" if a.variant in ("no_frkg","reason_no_frkg") else "flat_frkg" if a.variant=="flat_frkg" else "dynamic_frkg" if a.variant=="dynamic_frkg" else "full";model_kwargs={"top_k_feature":a.top_k_feature,"retrieval_temperature":a.retrieval_temperature,"global_feature_residual":a.global_feature_residual}
 if a.variant=="hybrid_cnn_frkg":model_kwargs.update({"encoder_type":"simple_cnn","classification_mode":a.hybrid_final_mode,"max_reasoning_residual":a.max_reasoning_residual,"max_knowledge_residual":a.max_knowledge_residual,"max_knowledge_logit_residual":a.max_knowledge_logit_residual,"knowledge_blend":a.knowledge_blend,"knowledge_classifier_mode":a.knowledge_classifier_mode,"knowledge_gate_mode":a.knowledge_gate_mode,"uncertainty_margin_threshold":a.uncertainty_margin_threshold,"uncertainty_temperature":a.uncertainty_temperature,"physics_retrieval":a.physics_retrieval,"physics_speed_augment":a.physics_speed_augment,"class_mechanism_names":cfg.CLASS_MECHANISM_NAMES,"detach_reasoning_backbone":a.hybrid_stage1_epochs!=0,"feature_mixstyle_p":a.feature_mixstyle_p,"feature_mixstyle_alpha":a.feature_mixstyle_alpha,"feature_mixstyle_extrapolation":a.feature_mixstyle_extrapolation})
 device=torch.device("cuda" if torch.cuda.is_available() else "cpu");model=core.HierarchicalFRKGModel(graph,model_variant,**model_kwargs).to(device);init_info=None
 if a.init_run:
  init_state=torch.load(cfg.RUN_ROOT/a.init_run/"best_model.pt",map_location="cpu",weights_only=False);ic=init_state["config"]
  if sorted(ic["source_conditions"])!=sources or ic["target_condition"]!=a.target_condition:raise RuntimeError("初始化权重的Source/Target配置不一致")
  current=model.state_dict();compatible={k:v for k,v in init_state["model"].items() if k in current and current[k].shape==v.shape};shape_skipped=[k for k,v in init_state["model"].items() if k in current and current[k].shape!=v.shape];missing,unexpected=model.load_state_dict(compatible,strict=False);init_info={"run":a.init_run,"missing_keys":list(missing),"unexpected_keys":list(unexpected),"shape_skipped":shape_skipped};print(f"从{a.init_run}初始化；新增参数={len(missing)}，形状变化跳过={len(shape_skipped)}，多余参数={len(unexpected)}")
 if a.disable_lora:
  for module in model.modules():
   if isinstance(module,core.LoRALinear):
    module.a.weight.data.zero_();module.b.weight.data.zero_();module.a.weight.requires_grad=False;module.b.weight.requires_grad=False
 pretrained_frozen=a.variant=="hybrid_cnn_frkg" and a.hybrid_stage1_epochs<0;two_stage=a.variant=="hybrid_cnn_frkg" and a.hybrid_stage1_epochs>0
 if pretrained_frozen:
  for module in (model.channel_gate,model.encoder,model.cnn_out_norm,model.cnn_classifier):
   for parameter in module.parameters():parameter.requires_grad=False
 if a.freeze_base_reasoning:
  if not a.init_run:raise ValueError("--freeze-base-reasoning requires --init-run")
  # Preserve the Source-only base decision boundary; train only the graph/retrieval branch.
  for module in (model.channel_gate,model.encoder,model.cnn_out_norm,model.cnn_classifier,model.blocks,model.norm,model.signal_to_reason,model.classifier):
   for parameter in module.parameters():parameter.requires_grad=False
  model.cls.requires_grad=False;model.pos.requires_grad=False
 opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=a.lr,weight_decay=5e-4);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.hybrid_stage1_epochs if two_stage else a.epochs);domain_id={x:i for i,x in enumerate(sources)}
 is_dynamic=model_variant=="dynamic_frkg"
 weights={"reason":0 if a.variant in ("no_reason","no_frkg") else a.lambda_reason,"path":0 if a.variant in ("no_path","no_frkg","reason_no_frkg") else a.lambda_path,"ri":0 if a.variant=="no_ri" else a.lambda_ri,"subgraph_consistency":a.lambda_subgraph if is_dynamic else 0,"retrieval_separation":a.lambda_retrieval_separation if is_dynamic else 0,"retrieval_diversity":a.lambda_retrieval_diversity if is_dynamic else 0,"retrieval_sparsity":a.lambda_retrieval_sparsity if is_dynamic else 0,"branch":a.lambda_branch if a.variant=="hybrid_cnn_frkg" else 0};outdir=cfg.RUN_ROOT/a.run_name;outdir.mkdir(parents=True,exist_ok=True);config={"version":"FRKG_V2_HYBRID_CNN" if a.variant=="hybrid_cnn_frkg" else "FRKG_V2_DYNAMIC_V2","variant":a.variant,"model_variant":model_variant,"model_kwargs":model_kwargs,"source_conditions":sources,"target_condition":a.target_condition,"target_data_used":False,"target_reasoning_masked":True,"target_reasoning_loaded":False,"reasoning_conditions_loaded":reasoning_conditions_loaded,"target_labels_used_for_training":False,"target_labels_used_for_model_selection":False,"reasoning_supervision":a.reasoning_supervision,"reasoning_uses_class_labels":a.reasoning_supervision=="structured","reasoning_audit":reasoning_audit,"graph_name":a.graph_name,"graph_type":gc["graph_type"],"graph_source_conditions":gc["source_conditions"],"train_repeats":a.train_repeats,"validation_repeats":val_repeats,"reason_repeat":a.reason_repeat,"input_shape":[4,1024],"normalization":a.normalization,"signal_mixstyle":a.signal_mixstyle,"mixstyle_p":a.mixstyle_p,"mixstyle_alpha":a.mixstyle_alpha,"amplitude_scale_min":a.amplitude_scale_min,"amplitude_scale_max":a.amplitude_scale_max,"graph_speed_warp":a.graph_speed_warp,"rpm_reference":a.rpm_reference,"hard_example_gamma":a.hard_example_gamma,"class_dro_eta":a.class_dro_eta,"seed":a.seed,"lora_enabled":not a.disable_lora,"classification_uses_only_z_reason":a.variant!="hybrid_cnn_frkg","classification_fusion":"simple_cnn_plus_gated_frkg_residual" if a.variant=="hybrid_cnn_frkg" else "reason_only","balanced_domain_class_batches":True,"dynamic_subgraph_retrieval":is_dynamic,"token_level_signal_knowledge_cross_attention":is_dynamic,"soft_to_hard_retrieval":is_dynamic,"retrieval_warmup_fraction":a.retrieval_warmup_fraction,"initialization":init_info,"loss_weights":weights,"epochs":a.epochs,"batch_size":a.batch_size,"names_by_level":graph["names_by_level"]};(outdir/"training_config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8");(outdir/"signal_stats.json").write_text(json.dumps({"mean":mean.tolist(),"std":std.tolist(),"normalization":a.normalization,"computed_from":"combined Source train only","source_conditions":sources},ensure_ascii=False,indent=2),encoding="utf-8")
 if a.variant=="hybrid_cnn_frkg":
  config["classification_fusion"]=a.hybrid_final_mode
  config["classification_uses_only_z_reason"]=a.hybrid_final_mode=="reason"
  config["lambda_graph_contrast"]=a.lambda_graph_contrast
  (outdir/"training_config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
 best=(-1.,-1.);logs=[];start=time.perf_counter();class_dro_q=torch.full((len(cfg.FAULTS),),1/len(cfg.FAULTS),device=device)
 if two_stage:model.classification_mode="cnn_only"
 for epoch in range(1,a.epochs+1):
  if two_stage and epoch==a.hybrid_stage1_epochs+1:
   torch.save({"model":model.state_dict(),"config":config,"mean":mean,"std":std,"graph":graph,"validation":evaluate(model,val_loader,device,a.rpm_reference)},outdir/"stage1_cnn_model.pt");model.classification_mode=a.hybrid_final_mode;best=(-1.,-1.)
   for module in (model.channel_gate,model.encoder,model.cnn_out_norm,model.cnn_classifier):
    for parameter in module.parameters():parameter.requires_grad=False
   opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=a.lr,weight_decay=5e-4);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,max(1,a.epochs-a.hybrid_stage1_epochs))
  stage1=two_stage and epoch<=a.hybrid_stage1_epochs;ratio=max(0,epoch-a.hybrid_stage1_epochs)/max(a.epochs-a.hybrid_stage1_epochs,1) if two_stage else epoch/max(a.epochs,1);progress=0. if ratio<=a.retrieval_warmup_fraction else (ratio-a.retrieval_warmup_fraction)/max(1-a.retrieval_warmup_fraction,1e-8);model.set_retrieval_progress(progress);model.train()
  if two_stage and not stage1:model.encoder.eval()
  sums=np.zeros(9);active_k=model.f
  for b in train_loader:
   signal=b["signal"].to(device);labels=b["label"].to(device);domains=torch.tensor([domain_id[x] for x in b["condition"]],device=device);signal=canonical_speed_warp(signal,b["condition"],a.rpm_reference);signal=signal_mixstyle(signal,domains,a.mixstyle_p,a.mixstyle_alpha) if a.signal_mixstyle else signal;signal=random_speed_warp(signal,a.graph_speed_warp) if not stage1 else signal;o=model(signal,domains,labels);class_logits=o["cnn_logits"] if stage1 else o["logits"];per_sample_ce=nn.functional.cross_entropy(class_logits,labels,label_smoothing=.05,reduction="none")
   if a.hard_example_gamma>0 and not stage1:
    with torch.no_grad():bp=o["base_reason_logits"].softmax(1);top2=bp.topk(2,dim=1).values;margin=top2[:,0]-top2[:,1];hard_weight=1+a.hard_example_gamma*(1-margin/margin.max().clamp_min(1e-6));hard_weight=hard_weight/hard_weight.mean()
    weighted_ce=per_sample_ce*hard_weight
   else:weighted_ce=per_sample_ce
   if a.class_dro_eta>0:
    group_losses=torch.stack([weighted_ce[labels==label].mean() for label in range(len(cfg.FAULTS))])
    with torch.no_grad():class_dro_q.mul_(torch.exp(a.class_dro_eta*group_losses.detach().clamp(max=10)));class_dro_q.div_(class_dro_q.sum())
    lc=(class_dro_q*group_losses).sum()
   else:lc=weighted_ce.mean()
   mask=b["reason_mask"].to(device).bool();lr=lc.new_zeros(());lp=lc.new_zeros(())
   if mask.any():
    if a.reasoning_supervision=="signal_only":
     evidence=b["targets"]["evidence"].to(device);ew=evidence[mask]/evidence[mask].sum(1,keepdim=True).clamp_min(1);teacher=nn.functional.normalize(ew@o["feature_nodes"].detach(),dim=1);lr=(1-nn.functional.cosine_similarity(o["z_reason"][mask],teacher,dim=1)).mean();lp=nn.functional.binary_cross_entropy_with_logits(o["path_logits"]["evidence"][mask],evidence[mask])
    else:
     mechanism=b["targets"]["mechanism"].to(device);mw=mechanism[mask]/mechanism[mask].sum(1,keepdim=True).clamp_min(1);teacher=nn.functional.normalize(mw@o["mechanism_nodes"].detach(),dim=1);lr=(1-nn.functional.cosine_similarity(o["z_reason"][mask],teacher,dim=1)).mean()
     level_losses=[]
     for level in cfg.LEVELS:level_losses.append(nn.functional.binary_cross_entropy_with_logits(o["path_logits"][level][mask],b["targets"][level].to(device)[mask]))
     lp=torch.stack(level_losses).mean()
   inv_rep=o["z_signal"] if a.variant=="feature_invariance" else o["z_reason"];lri=invariance_loss(inv_rep,labels,domains)
   if is_dynamic:lcon,lsep,ldiv,lsparse=retrieval_regularization(o["retrieval_probabilities"],labels,domains);active_k=int(o["retrieval_active_k"])
   else:lcon=lsep=ldiv=lsparse=lc.new_zeros(())
   branch_loss=nn.functional.cross_entropy(o["graph_reason_logits"],labels,label_smoothing=.05) if a.variant=="hybrid_cnn_frkg" else lc.new_zeros(());graph_contrast=cross_domain_supervised_contrastive(o["z_graph_reason"],labels,domains) if is_dynamic else lc.new_zeros(());retrieval_target=nn.functional.binary_cross_entropy_with_logits(o["retrieval_logits"][mask],b["targets"]["evidence"].to(device)[mask]) if is_dynamic and mask.any() else lc.new_zeros(())
   ramp=0. if stage1 else min(1.,max(1,epoch-a.hybrid_stage1_epochs)/10);loss=lc+ramp*(weights["reason"]*lr+weights["path"]*lp+weights["ri"]*lri+weights["subgraph_consistency"]*lcon+weights["retrieval_separation"]*lsep+weights["retrieval_diversity"]*ldiv+weights["retrieval_sparsity"]*lsparse+weights["branch"]*branch_loss+a.lambda_graph_contrast*graph_contrast+a.lambda_retrieval_target*retrieval_target);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();sums += [float(loss),float(lc),float(lr),float(lp),float(lri),float(lcon),float(lsep),float(ldiv),float(lsparse)]
  scheduler.step();m=evaluate(model,val_loader,device,a.rpm_reference);row=[epoch,*(sums/len(train_loader)),active_k,m["accuracy"],m["macro_f1"],scheduler.get_last_lr()[0],time.perf_counter()-start];logs.append(row);print(f"Epoch {epoch:03d} total={row[1]:.4f} cls={row[2]:.4f} reason={row[3]:.4f} path={row[4]:.4f} RI={row[5]:.4f} con={row[6]:.4f} sep={row[7]:.4f} div={row[8]:.4f} sparse={row[9]:.4f} K={row[10]} source-val-acc={row[11]:.4%} macroF1={row[12]:.4%} nll={m['nll']:.4f}")
  score=(m["macro_f1"],m["accuracy"],-m["nll"])
  if score>best:best=score;torch.save({"model":model.state_dict(),"config":config,"mean":mean,"std":std,"graph":graph,"validation":m},outdir/"best_model.pt")
 torch.save({"model":model.state_dict(),"config":config,"mean":mean,"std":std,"graph":graph,"validation":evaluate(model,val_loader,device,a.rpm_reference)},outdir/"final_model.pt")
 with (outdir/"training_log.csv").open("w",newline="",encoding="utf-8") as f:w=csv.writer(f);w.writerow(["epoch","loss_total","loss_cls","loss_reason","loss_path","loss_RI","loss_subgraph_consistency","loss_retrieval_separation","loss_retrieval_diversity","loss_retrieval_sparsity","active_top_k","source_val_accuracy","source_val_macro_f1","lr","elapsed_sec"]);w.writerows(logs)
 print(f"训练完成：{outdir}")
if __name__=="__main__":main()
