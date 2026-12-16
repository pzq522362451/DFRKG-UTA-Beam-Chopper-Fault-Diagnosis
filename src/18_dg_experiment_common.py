from __future__ import annotations
import argparse,csv,importlib,json,pickle,random,time
from collections import defaultdict
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.autograd import Function
from torch.utils.data import DataLoader,Dataset,Sampler

cfg=importlib.import_module("00_frkg_config")
frkg_core=importlib.import_module("06_frkg_reasoning_core")

def _numpy_frombuffer_compat(buf,dtype,shape,order,axis_order=None):
 array=np.frombuffer(buf,dtype=dtype)
 if order=="K" and axis_order is not None:return array.reshape(shape,order="C").transpose(axis_order)
 return array.reshape(shape,order=order)

class NumpyCompatUnpickler(pickle.Unpickler):
 def find_class(self,module,name):
  if module in ("numpy._core.numeric","numpy.core.numeric") and name=="_frombuffer":return _numpy_frombuffer_compat
  return super().find_class(module,name)

def load_arrays(split,conditions,repeats):
 xs=[];ys=[];domains=[]
 for di,condition in enumerate(conditions):
  for repeat in repeats:
   for label,(code,name) in enumerate(cfg.FAULTS):
    p=cfg.processed_path(code,name,condition,split,repeat)
    if not p.exists():raise FileNotFoundError(p)
    with p.open("rb") as f:x=np.asarray(NumpyCompatUnpickler(f).load(),np.float32)
    if x.ndim!=3 or x.shape[1:]!=(cfg.INPUT_CHANNELS,cfg.WINDOW_SIZE):raise ValueError(f"{p}: expected [N,{cfg.INPUT_CHANNELS},{cfg.WINDOW_SIZE}], got {x.shape}")
    xs.append(x);ys.extend([label]*len(x));domains.extend([di]*len(x))
 return np.concatenate(xs),np.asarray(ys,np.int64),np.asarray(domains,np.int64)

def normalize_signal(x,mean,std,mode):
 if mode=="window_channel_zscore":
  center=x.mean(1,keepdims=True);scale=x.std(1,keepdims=True);return (x-center)/np.maximum(scale,1e-6)
 if mode=="window_global_rms":
  centered=x-x.mean(1,keepdims=True);scale=np.sqrt(np.mean(centered*centered));return centered/max(float(scale),1e-6)
 return (x-mean)/std

class SignalData(Dataset):
 def __init__(self,x,y,d,mean,std,augment=False,normalization="window_channel_zscore"):self.x=x;self.y=y;self.d=d;self.mean=mean[:,None];self.std=std[:,None];self.augment=augment;self.normalization=normalization
 def __len__(self):return len(self.x)
 def __getitem__(self,i):
  x=normalize_signal(self.x[i],self.mean,self.std,self.normalization)
  if self.augment:
   x=np.roll(x,np.random.randint(-96,97),axis=1)*np.random.uniform(.92,1.08)
   x=x*np.random.uniform(.88,1.12,size=(cfg.INPUT_CHANNELS,1)).astype(np.float32)
   if np.random.rand()<.5:x=x+np.random.normal(0,.015,size=x.shape).astype(np.float32)
  return torch.from_numpy(np.asarray(x,np.float32)),int(self.y[i]),int(self.d[i])

class BalancedSampler(Sampler):
 def __init__(self,y,d,batch_size,seed=42):
  self.groups=defaultdict(list);self.batch_size=batch_size;self.seed=seed
  for i,(yy,dd) in enumerate(zip(y,d)):self.groups[(int(dd),int(yy))].append(i)
  self.keys=sorted(self.groups);self.per=max(1,batch_size//len(self.keys));self.steps=max(1,len(y)//(self.per*len(self.keys)))
 def __len__(self):return self.steps
 def __iter__(self):
  rng=random.Random(self.seed+random.randint(0,10**6))
  for _ in range(self.steps):
   batch=[]
   for key in self.keys:
    g=self.groups[key];batch+=rng.sample(g,self.per) if len(g)>=self.per else [rng.choice(g) for _ in range(self.per)]
   rng.shuffle(batch);yield batch

class MixStyle(nn.Module):
 def __init__(self,p=.5,alpha=.1):super().__init__();self.p=p;self.alpha=alpha
 def forward(self,x):
  if not self.training or torch.rand(())>self.p:return x
  mu=x.mean(-1,keepdim=True);sig=(x.var(-1,keepdim=True,unbiased=False)+1e-6).sqrt();z=(x-mu)/sig
  perm=torch.randperm(len(x),device=x.device);beta=torch.distributions.Beta(self.alpha,self.alpha);lam=beta.sample((len(x),1,1)).to(x.device)
  return z*(lam*sig+(1-lam)*sig[perm])+(lam*mu+(1-lam)*mu[perm])

class Encoder(nn.Module):
 def __init__(self,mixstyle=False,d=128):
  super().__init__();self.gate=frkg_core.ChannelGate();self.b1=nn.Sequential(nn.Conv1d(cfg.INPUT_CHANNELS,64,9,2,4),nn.BatchNorm1d(64),nn.GELU(),nn.Conv1d(64,96,7,2,3),nn.BatchNorm1d(96),nn.GELU());self.mix=MixStyle() if mixstyle else nn.Identity();self.b2=nn.Sequential(nn.Conv1d(96,d,5,2,2),nn.BatchNorm1d(d),nn.GELU(),nn.Conv1d(d,d,5,2,2),nn.BatchNorm1d(d),nn.GELU(),nn.AdaptiveAvgPool1d(1));self.out=nn.LayerNorm(d)
 def forward(self,x):x,_=self.gate(x);return self.out(self.b2(self.mix(self.b1(x))).squeeze(-1))

class PlainCNNEncoder(nn.Module):
 """普通CNN消融基线：无ChannelGate、无Transformer、无FRKG、无LoRA。"""
 def __init__(self,d=128):
  super().__init__();self.net=nn.Sequential(nn.Conv1d(cfg.INPUT_CHANNELS,32,9,2,4),nn.ReLU(),nn.MaxPool1d(2),nn.Conv1d(32,64,7,2,3),nn.ReLU(),nn.MaxPool1d(2),nn.Conv1d(64,d,5,2,2),nn.ReLU(),nn.AdaptiveAvgPool1d(1))
 def forward(self,x):return self.net(x).squeeze(-1)

class BaseModel(nn.Module):
 def __init__(self,method,domains,classes=None,d=128):
  super().__init__();classes=len(cfg.FAULTS) if classes is None else classes;self.method=method;self.encoder=PlainCNNEncoder(d) if method=="plaincnn" else Encoder(method=="mixstyle",d);self.classifier=nn.Linear(d,classes) if method=="plaincnn" else nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Dropout(.3),nn.Linear(d,classes));self.domain_head=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,domains))
  if method=="dfdn":self.fault_proj=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.LayerNorm(d));self.domain_proj=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.LayerNorm(d));self.fuse=nn.Sequential(nn.Linear(d*2,2),nn.Softmax(-1));self.reconstruct=nn.Linear(d*2,d)
  if method=="cis2n":self.register_buffer("rff_w",torch.randn(d,256));self.register_buffer("rff_b",2*np.pi*torch.rand(256))
 def forward(self,x,grl=0.):
  z=self.encoder(x);extra={}
  if self.method=="dfdn":
   zf=self.fault_proj(z);zd=self.domain_proj(z);w=self.fuse(torch.cat([zf,zd],1));rep=w[:,:1]*zf+w[:,1:]*zd;extra={"zf":zf,"zd":zd,"recon":self.reconstruct(torch.cat([zf,zd],1)),"base":z,"domain_logits":self.domain_head(zd),"fusion_weights":w}
  else:rep=z;extra["domain_logits"]=self.domain_head(grad_reverse(z,grl))
  return self.classifier(rep),rep,extra

class GRL(Function):
 @staticmethod
 def forward(ctx,x,l):ctx.l=l;return x.view_as(x)
 @staticmethod
 def backward(ctx,g):return -ctx.l*g,None
def grad_reverse(x,l):return GRL.apply(x,l)

def coral(z,d):
 vals=[]
 for a in d.unique():
  for b in d.unique():
   if int(a)>=int(b):continue
   x=z[d==a];y=z[d==b]
   if len(x)<2 or len(y)<2:continue
   xm=x-x.mean(0);ym=y-y.mean(0);cx=xm.T@xm/(len(x)-1);cy=ym.T@ym/(len(y)-1);vals.append((cx-cy).square().mean())
 return torch.stack(vals).mean() if vals else z.new_zeros(())

def cis2n_loss(model,z,y,d):
 phi=(2/256)**.5*torch.cos(z@model.rff_w+model.rff_b);cov=(phi-phi.mean(0)).T@(phi-phi.mean(0))/max(len(phi)-1,1);ind=(cov-torch.diag(torch.diag(cov))).square().mean();shift=[]
 for c in y.unique():
  centers=[z[(y==c)&(d==dd)].mean(0) for dd in d.unique() if ((y==c)&(d==dd)).any()]
  for i in range(len(centers)):
   for j in range(i+1,len(centers)):shift.append((centers[i]-centers[j]).abs().mean())
 return ind+(torch.stack(shift).mean() if shift else z.new_zeros(()))

def evaluate(model,loader,device):
 model.eval();true=[];pred=[]
 with torch.no_grad():
  for x,y,_ in loader:true+=y.tolist();pred+=model(x.to(device))[0].argmax(1).cpu().tolist()
 return frkg_core.metrics(true,pred,cfg.FAULTS)

def run(method,description):
 ap=argparse.ArgumentParser(description=description);ap.add_argument("--source-conditions",nargs="+",required=True,choices=["S1","S2","S3"]);ap.add_argument("--target-condition",required=True,choices=["S1","S2","S3"]);ap.add_argument("--run-name",required=True);ap.add_argument("--epochs",type=int,default=50);ap.add_argument("--batch-size",type=int,default=64);ap.add_argument("--lr",type=float,default=2e-4);ap.add_argument("--seed",type=int,default=42);ap.add_argument("--lambda-dg",type=float,default=.1);ap.add_argument("--train-repeats",nargs="+",default=["R01"]);ap.add_argument("--target-repeat",default="R01");ap.add_argument("--normalization",choices=["source_zscore","window_channel_zscore","window_global_rms"],default="window_channel_zscore");a=ap.parse_args()
 sources=sorted(set(a.source_conditions));target=a.target_condition
 if target in sources:raise ValueError("Source-only violation: target appears in source list")
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 tx,ty,td=load_arrays("train",sources,a.train_repeats);vx,vy,vd=load_arrays("test",sources,a.train_repeats)
 total=tx.sum((0,2),dtype=np.float64);sq=(tx*tx).sum((0,2),dtype=np.float64);count=tx.shape[0]*tx.shape[2];mean=(total/count).astype(np.float32);std=np.sqrt(np.maximum(sq/count-mean*mean,1e-12)).astype(np.float32)
 train=SignalData(tx,ty,td,mean,std,True,a.normalization);val=SignalData(vx,vy,vd,mean,std,normalization=a.normalization);train_loader=DataLoader(train,batch_sampler=BalancedSampler(ty,td,a.batch_size,a.seed));val_loader=DataLoader(val,a.batch_size)
 device=torch.device("cuda" if torch.cuda.is_available() else "cpu");model=BaseModel(method,len(sources)).to(device);opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=5e-4);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs)
 out=cfg.RUN_ROOT/a.run_name;out.mkdir(parents=True,exist_ok=True);config={"method":method,"description":description,"source_conditions":sources,"target_condition":target,"target_data_used":False,"target_reasoning_masked":True,"target_reasoning_loaded":False,"target_labels_used_for_training":False,"target_labels_used_for_model_selection":False,"target_reasoning_used":False,"normalization":a.normalization,"input_shape":[cfg.INPUT_CHANNELS,cfg.WINDOW_SIZE],"train_repeats":a.train_repeats,"target_repeat":a.target_repeat,"epochs":a.epochs,"seed":a.seed,"lambda_dg":a.lambda_dg};(out/"training_config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
 best=(-1.,-1.);logs=[];start=time.perf_counter()
 for epoch in range(1,a.epochs+1):
  model.train();s=np.zeros(4)
  for x,y,d in train_loader:
   x,y,d=x.to(device),y.to(device),d.to(device);progress=(epoch-1)/max(a.epochs-1,1);grl=2/(1+np.exp(-10*progress))-1;logits,z,e=model(x,grl);lc=nn.functional.cross_entropy(logits,y,label_smoothing=.05);ld=lc.new_zeros(())
   if method=="coral":ld=coral(z,d)
   elif method=="dann":ld=nn.functional.cross_entropy(e["domain_logits"],d)
   elif method=="dfdn":ld=nn.functional.cross_entropy(e["domain_logits"],d)+.1*nn.functional.mse_loss(e["recon"],e["base"])+.1*(nn.functional.normalize(e["zf"],dim=1)*nn.functional.normalize(e["zd"],dim=1)).sum(1).abs().mean()+coral(e["zf"],d)
   elif method=="cis2n":ld=cis2n_loss(model,z,y,d)
   loss=lc+a.lambda_dg*ld;opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();s += [float(loss),float(lc),float(ld),len(y)]
  sched.step();m=evaluate(model,val_loader,device);logs.append([epoch,s[0]/len(train_loader),s[1]/len(train_loader),s[2]/len(train_loader),m["accuracy"],m["macro_f1"],time.perf_counter()-start]);score=(m["macro_f1"],m["accuracy"]);print(f"Epoch {epoch:03d} loss={logs[-1][1]:.4f} cls={logs[-1][2]:.4f} dg={logs[-1][3]:.4f} source-val-acc={m['accuracy']:.4%} F1={m['macro_f1']:.4%}")
  if score>best:best=score;torch.save({"model":model.state_dict(),"config":config,"mean":mean,"std":std,"validation":m},out/"best_model.pt")
 with (out/"training_log.csv").open("w",newline="",encoding="utf-8") as f:w=csv.writer(f);w.writerow(["epoch","loss","classification_loss","dg_loss","source_val_accuracy","source_val_macro_f1","elapsed_sec"]);w.writerows(logs)
 state=torch.load(out/"best_model.pt",map_location="cpu",weights_only=False);model.load_state_dict(state["model"])
 x,y,d=load_arrays("test",[target],[a.target_repeat]);ds=SignalData(x,y,d,state["mean"],state["std"],normalization=a.normalization);overall=evaluate(model,DataLoader(ds,a.batch_size),device)
 overall.update({"samples":len(y),"source_conditions":sources,"target_condition":target,"repeat":a.target_repeat,"strict_source_only":True,"target_reasoning_masked":True,"target_reasoning_loaded":False,"target_labels_used_for_model_input":False,"target_labels_used_for_model_selection":False,"target_labels_used_for_metrics_only":True,"normalization":a.normalization});(out/"target_metrics.json").write_text(json.dumps(overall,ensure_ascii=False,indent=2),encoding="utf-8");print(json.dumps({"target":target,"samples":len(y),"accuracy":overall["accuracy"],"macro_f1":overall["macro_f1"]},ensure_ascii=False,indent=2))
