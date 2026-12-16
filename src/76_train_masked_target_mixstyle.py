from __future__ import annotations
import argparse,importlib,json,random,time
import numpy as np,torch
from torch import nn
from torch.utils.data import DataLoader,Dataset

cfg=importlib.import_module("00_frkg_config")
core=importlib.import_module("06_frkg_reasoning_core")
source_train=importlib.import_module("07_train_frkg_reasoning_dg")

def load_unlabeled_target(condition,split,repeat):
 arrays=[]
 for code,name in cfg.FAULTS:
  path=cfg.processed_path(code,name,condition,split,repeat)
  with path.open("rb") as handle:arrays.append(np.asarray(source_train.NumpyCompatUnpickler(handle).load(),np.float32))
 # Class-coded storage paths are used only to enumerate all benchmark files; boundaries and labels are discarded here.
 return np.concatenate(arrays)

class UnlabeledTargetData(Dataset):
 def __init__(self,x,mean,std,augment=True):self.x=x;self.mean=np.asarray(mean,np.float32)[:,None];self.std=np.asarray(std,np.float32)[:,None];self.augment=augment
 def __len__(self):return len(self.x)
 def __getitem__(self,index):
  x=(self.x[index]-self.mean)/self.std
  if self.augment:
   x=np.roll(x,np.random.randint(-48,49),axis=1)*np.random.uniform(.8,1.2);x=x*np.random.uniform(.9,1.1,size=(cfg.INPUT_CHANNELS,1)).astype(np.float32)
   if np.random.rand()<.5:x=x+np.random.normal(0,.01,size=x.shape).astype(np.float32)
  return torch.from_numpy(np.asarray(x,np.float32))

def freeze_batchnorm_statistics(model):
 for module in model.modules():
  if isinstance(module,nn.BatchNorm1d):module.eval()

def target_information_loss(logits):
 probs=logits.softmax(1).clamp_min(1e-8);conditional=-(probs*probs.log()).sum(1).mean();mean=probs.mean(0);diversity=(mean*mean.log()).sum()
 return conditional+diversity,conditional,mean

def coral_loss(source,target):
 source_mean=source.mean(0,keepdim=True);target_mean=target.mean(0,keepdim=True);source=source-source_mean;target=target-target_mean;source_cov=source.T@source/max(len(source)-1,1);target_cov=target.T@target/max(len(target)-1,1)
 return (source_cov-target_cov).square().mean()+(source_mean-target_mean).square().mean()

def target_audit(model,loader,device):
 model.eval();entropy=0.;count=0;mean=torch.zeros(len(cfg.FAULTS),device=device)
 with torch.no_grad():
  for signal in loader:
   probs=model(signal.to(device))["logits"].softmax(1);entropy+=float((-(probs.clamp_min(1e-8)*probs.clamp_min(1e-8).log()).sum(1)).sum());mean+=probs.sum(0);count+=len(signal)
 mean=(mean/max(count,1)).cpu().tolist();return {"entropy":entropy/max(count,1),"mean_probability":mean,"predicted_fraction_sum":float(sum(mean))}

def main():
 ap=argparse.ArgumentParser(description="Masked-Target feature MixStyle adaptation without Target labels or Target normalization statistics")
 ap.add_argument("--init-run",required=True);ap.add_argument("--run-name",required=True);ap.add_argument("--target-condition",default="S1",choices=cfg.CONDITIONS);ap.add_argument("--target-repeat",default="R01")
 ap.add_argument("--epochs",type=int,default=6);ap.add_argument("--batch-size",type=int,default=128);ap.add_argument("--lr",type=float,default=5e-5);ap.add_argument("--seed",type=int,default=42)
 ap.add_argument("--mixstyle-p",type=float,default=1.);ap.add_argument("--mixstyle-alpha",type=float,default=.1);ap.add_argument("--target-style-strength",type=float,default=1.);ap.add_argument("--lambda-information",type=float,default=.05);ap.add_argument("--lambda-coral",type=float,default=0.);ap.add_argument("--lambda-pseudo",type=float,default=0.);ap.add_argument("--pseudo-threshold",type=float,default=.9);ap.add_argument("--source-speed-warp",type=float,default=.55);a=ap.parse_args()
 if not 0<=a.mixstyle_p<=1 or not 0<=a.target_style_strength<=1:raise ValueError("MixStyle probability and strength must lie in [0,1]")
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
 init=torch.load(cfg.RUN_ROOT/a.init_run/"best_model.pt",map_location="cpu",weights_only=False);base_conf=init["config"];sources=base_conf["source_conditions"]
 if a.target_condition!=base_conf["target_condition"] or a.target_condition in sources:raise RuntimeError("Source/Target configuration mismatch")
 model_kwargs=dict(base_conf.get("model_kwargs",{}));model_kwargs.update({"feature_mixstyle_p":a.mixstyle_p,"feature_mixstyle_alpha":a.mixstyle_alpha,"feature_mixstyle_extrapolation":a.target_style_strength,"detach_reasoning_backbone":False})
 device=torch.device("cuda" if torch.cuda.is_available() else "cpu");model=core.HierarchicalFRKGModel(init["graph"],base_conf["model_variant"],**model_kwargs).to(device);model.load_state_dict(init["model"],strict=True);model.set_retrieval_progress(1.)
 sx,sy,smeta=source_train.load_arrays("train",sources,["R01"]);vx,vy,vmeta=source_train.load_arrays("test",sources,["R01"]);mean=np.asarray(init["mean"],np.float32);std=np.asarray(init["std"],np.float32)
 source_ds=source_train.Data(sx,sy,smeta,mean,std,augment=True,normalization="source_zscore",amplitude_scale_min=.5,amplitude_scale_max=1.25);source_loader=DataLoader(source_ds,batch_sampler=source_train.DomainClassBalancedSampler(smeta,a.batch_size,a.seed));source_val=DataLoader(source_train.Data(vx,vy,vmeta,mean,std,normalization="source_zscore"),a.batch_size)
 target_x=load_unlabeled_target(a.target_condition,"train",a.target_repeat);target_ds=UnlabeledTargetData(target_x,mean,std,True);target_loader=DataLoader(target_ds,a.batch_size,shuffle=True,drop_last=True);target_audit_loader=DataLoader(UnlabeledTargetData(target_x,mean,std,False),a.batch_size,shuffle=False)
 optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=5e-4);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,a.epochs);out=cfg.RUN_ROOT/a.run_name;out.mkdir(parents=True,exist_ok=True)
 config={**base_conf,"version":"FRKG_V2_MASKED_TARGET_MIXSTYLE_UDA","model_kwargs":model_kwargs,"init_run":a.init_run,"target_unlabeled_train_signals_used":True,"target_training_labels_loaded":False,"target_labels_used_for_training":False,"target_pseudo_labels_used_for_training":a.lambda_pseudo>0,"target_labels_used_for_model_selection":False,"target_reasoning_masked":True,"target_reasoning_loaded":False,"target_normalization_statistics_recomputed":False,"normalization":"source_zscore","batchnorm_running_statistics_frozen":True,"reasoning_backbone_detached_during_adaptation":False,"mixstyle_protocol":"Source content mixed only with same-pseudo-class unlabeled Target feature mean/std; Target pseudo-labels come from the current Source-initialized model and real Target labels are never loaded","mixstyle_p":a.mixstyle_p,"target_style_strength":a.target_style_strength,"lambda_information":a.lambda_information,"lambda_coral":a.lambda_coral,"lambda_pseudo":a.lambda_pseudo,"pseudo_threshold":a.pseudo_threshold,"epochs":a.epochs,"seed":a.seed}
 (out/"training_config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8");best=(-1.,-1.);logs=[];start=time.perf_counter()
 for epoch in range(1,a.epochs+1):
  model.train();freeze_batchnorm_statistics(model);target_iter=iter(target_loader);totals=np.zeros(7)
  for batch in source_loader:
   try:target_signal=next(target_iter)
   except StopIteration:target_iter=iter(target_loader);target_signal=next(target_iter)
   source_signal=batch["signal"].to(device);source_labels=batch["label"].to(device);source_domains=torch.tensor([sources.index(x) for x in batch["condition"]],device=device);source_signal=source_train.random_speed_warp(source_signal,a.source_speed_warp);target_signal=target_signal.to(device);n=len(source_signal)
   model.eval()
   with torch.no_grad():teacher_prob=model(target_signal)["logits"].softmax(1);target_confidence,target_pseudo=teacher_prob.max(1)
   model.train();freeze_batchnorm_statistics(model);signal=torch.cat([source_signal,target_signal]);domains=torch.cat([source_domains,torch.full((len(target_signal),),len(sources),device=device,dtype=torch.long)]);masked_labels=torch.cat([source_labels,-target_pseudo-1])
   output=model(signal,domains,masked_labels);source_loss=nn.functional.cross_entropy(output["logits"][:n],source_labels,label_smoothing=.05);information,conditional,_=target_information_loss(output["logits"][n:]);coral=coral_loss(output["z_signal"][:n],output["z_signal"][n:])+coral_loss(output["z_reason"][:n],output["z_reason"][n:]);confident=target_confidence>=a.pseudo_threshold;pseudo_loss=nn.functional.cross_entropy(output["logits"][n:][confident],target_pseudo[confident]) if confident.any() else source_loss.new_zeros(());loss=source_loss+a.lambda_information*information+a.lambda_coral*coral+a.lambda_pseudo*pseudo_loss
   optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();totals += [float(loss),float(source_loss),float(information),float(conditional),float(coral),float(pseudo_loss),float(confident.float().mean())]
  scheduler.step();source_metrics=source_train.evaluate(model,source_val,device);audit=target_audit(model,target_audit_loader,device);row={"epoch":epoch,"loss":totals[0]/len(source_loader),"source_loss":totals[1]/len(source_loader),"target_information":totals[2]/len(source_loader),"target_conditional_entropy":totals[3]/len(source_loader),"coral_loss":totals[4]/len(source_loader),"pseudo_loss":totals[5]/len(source_loader),"pseudo_acceptance":totals[6]/len(source_loader),"source_val_accuracy":source_metrics["accuracy"],"source_val_macro_f1":source_metrics["macro_f1"],"target_unlabeled_entropy":audit["entropy"],"target_mean_probability":audit["mean_probability"],"elapsed_sec":time.perf_counter()-start};logs.append(row);print(json.dumps(row,ensure_ascii=False))
  score=(source_metrics["macro_f1"],-audit["entropy"])
  if score>best:best=score;torch.save({"model":model.state_dict(),"config":config,"mean":mean,"std":std,"graph":init["graph"],"source_validation":source_metrics,"target_unlabeled_audit":audit},out/"best_model.pt")
 torch.save({"model":model.state_dict(),"config":config,"mean":mean,"std":std,"graph":init["graph"],"source_validation":source_train.evaluate(model,source_val,device),"target_unlabeled_audit":target_audit(model,target_audit_loader,device)},out/"final_model.pt");(out/"training_log.json").write_text(json.dumps(logs,ensure_ascii=False,indent=2),encoding="utf-8");print(f"training complete: {out}")

if __name__=="__main__":main()
