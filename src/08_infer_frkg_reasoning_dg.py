from __future__ import annotations
import argparse,csv,importlib,json,pickle
import numpy as np,torch
from torch.utils.data import DataLoader,Dataset
cfg=importlib.import_module("00_frkg_config");core=importlib.import_module("06_frkg_reasoning_core");trainer=importlib.import_module("07_train_frkg_reasoning_dg")

def _numpy_frombuffer_compat(buf,dtype,shape,order,axis_order=None):
 array=np.frombuffer(buf,dtype=dtype)
 if order=="K" and axis_order is not None:return array.reshape(shape,order="C").transpose(axis_order)
 return array.reshape(shape,order=order)

class NumpyCompatUnpickler(pickle.Unpickler):
 def find_class(self,module,name):
  if module in ("numpy._core.numeric","numpy.core.numeric") and name=="_frombuffer":return _numpy_frombuffer_compat
  return super().find_class(module,name)

def channel_stats(x):
 out=[]
 for ch in x:
  mean=float(ch.mean());std=float(ch.std());rms=float(np.sqrt(np.mean(ch*ch)));p2p=float(np.ptp(ch));z=(ch-mean)/(std+1e-12);kurt=float(np.mean(z**4));skew=float(np.mean(z**3));crest=float(np.max(np.abs(ch))/(rms+1e-12));density=float(np.mean(np.abs(ch-mean)>3*(std+1e-12)));segments=ch.reshape(8,-1);seg_rms=np.sqrt(np.mean(segments*segments,axis=1));seg_mean=segments.mean(1);rms_cv=float(seg_rms.std()/(seg_rms.mean()+1e-12));mean_range=float(np.ptp(seg_mean));out.append({"Mean":mean,"RMS":rms,"Kurtosis":kurt,"P2P":p2p,"CrestFactor":crest,"TransientDensity":density,"SegmentRMSCV":rms_cv,"SegmentMeanRange":mean_range,"AbsSkewness":abs(skew)})
 return out

def normalize_signal(x,mean,std,mode):
 if mode=="window_channel_zscore":
  center=x.mean(1,keepdims=True);scale=x.std(1,keepdims=True)
  return (x-center)/np.maximum(scale,1e-6)
 if mode=="window_global_rms":
  centered=x-x.mean(1,keepdims=True);scale=np.sqrt(np.mean(centered*centered))
  return centered/max(float(scale),1e-6)
 return (x-mean)/std

class TargetData(Dataset):
 def __init__(self,condition,repeat,mean,std,limit,normalization="source_zscore"):
  self.rows=[];self.mean=np.asarray(mean,np.float32)[:,None];self.std=np.asarray(std,np.float32)[:,None];self.normalization=normalization
  for label,(code,name) in enumerate(cfg.FAULTS):
   p=cfg.processed_path(code,name,condition,"test",repeat)
   if not p.exists():raise FileNotFoundError(p)
   with p.open("rb") as f:x=np.asarray(NumpyCompatUnpickler(f).load(),np.float32)
   count=len(x) if limit<=0 else min(limit,len(x))
   for i in range(count):self.rows.append((x[i],label,f"{condition}/{repeat}/{code}/sample_{i+1:03d}"))
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  raw,label,key=self.rows[i];signal=normalize_signal(raw,self.mean,self.std,self.normalization);return{"signal":torch.from_numpy(np.asarray(signal,np.float32)),"raw":torch.from_numpy(raw),"evaluation_label":label,"key":key}

def best_path(af,ap,am,graph):
 fp=graph["adj_feature_phenomenon"].numpy();pm=graph["adj_phenomenon_mechanism"].numpy();best=None
 for f,p in zip(*np.where(fp>0)):
  for m in np.where(pm[p]>0)[0]:
   score=float(af[f]+ap[p]+am[m]+.05*fp[f,p]+.05*pm[p,m])
   if best is None or score>best[0]:best=(score,f,p,m)
 if best is None:return []
 _,f,p,m=best;names=graph["names_by_level"];return[{"level":"evidence","node":names["evidence"][f],"attention":float(af[f])},{"level":"phenomenon","node":names["phenomenon"][p],"attention":float(ap[p])},{"level":"mechanism","node":names["mechanism"][m],"attention":float(am[m])}]

def evidence_support_channel(node,stats):
 # 解释证据应由最能支持当前节点的真实通道决定，而不是机械地使用注意力最大通道。
 score={
  "rms_high":lambda s:s["RMS"],"kurtosis_high":lambda s:s["Kurtosis"],"p2p_high":lambda s:s["P2P"],
  "isolated_peak":lambda s:s["CrestFactor"],"extreme_transient":lambda s:s["CrestFactor"],
  "local_anomaly":lambda s:s["CrestFactor"],"impulse_cluster":lambda s:s["TransientDensity"],
  "periodic_impulse":lambda s:s["TransientDensity"],"nonstationarity":lambda s:s["SegmentRMSCV"],
  "amplitude_modulation":lambda s:s["SegmentRMSCV"],"waveform_distortion":lambda s:s["AbsSkewness"],
  "baseline_drift":lambda s:s["SegmentMeanRange"],"dc_offset":lambda s:abs(s["Mean"]),
  "stable_fluctuation":lambda s:1/(s["SegmentRMSCV"]+s["TransientDensity"]+1e-6),
  "stable_background":lambda s:1/(s["RMS"]*s["CrestFactor"]+1e-6),
 }.get(node,lambda s:s["RMS"])
 return int(np.argmax([score(s) for s in stats]))

def main():
 ap=argparse.ArgumentParser(description="FRKG_V2严格Target推理与证据路径输出");ap.add_argument("--run-name",default="S1_S2_to_S3_dynamic");ap.add_argument("--target-condition",default="S3",choices=cfg.CONDITIONS);ap.add_argument("--repeat",default="R01");ap.add_argument("--limit-per-class",type=int,default=0);ap.add_argument("--batch-size",type=int,default=64);ap.add_argument("--checkpoint",choices=["best_model.pt","final_model.pt"],default="best_model.pt");a=ap.parse_args();model_dir=cfg.RUN_ROOT/a.run_name;state=torch.load(model_dir/a.checkpoint,map_location="cpu",weights_only=False);conf=state["config"]
 if a.target_condition!=conf["target_condition"] or a.target_condition in conf["source_conditions"] or conf.get("target_data_used") or conf.get("target_reasoning_loaded"):raise RuntimeError("Source-only配置校验失败")
 if a.target_condition in conf.get("reasoning_conditions_loaded",conf["source_conditions"]):raise RuntimeError("Target reasoning leakage: target appears in reasoning_conditions_loaded")
 ds=TargetData(a.target_condition,a.repeat,state["mean"],state["std"],a.limit_per_class,conf.get("normalization","source_zscore"));loader=DataLoader(ds,a.batch_size,shuffle=False);device=torch.device("cuda" if torch.cuda.is_available() else "cpu");model=core.HierarchicalFRKGModel(state["graph"],conf["model_variant"],**conf.get("model_kwargs",{})).to(device);model.load_state_dict(state["model"]);model.eval();results=[]
 with torch.no_grad():
  for b in loader:
   signal=b["signal"].to(device);rpm_reference=float(conf.get("rpm_reference",0.));signal=trainer.fixed_speed_warp(signal,rpm_reference/cfg.CONDITION_RPM[a.target_condition]) if rpm_reference>0 else signal;o=model(signal);probs=o["logits"].softmax(1).cpu();pred=probs.argmax(1);cw=o["channel_weights"].cpu().numpy();afs=o["attention_feature"].cpu().numpy();aps=o["attention_phenomenon"].cpu().numpy();ams=o["attention_mechanism"].cpu().numpy();rps=o["retrieval_probabilities"].cpu().numpy();ris=o["retrieved_feature_indices"].cpu().numpy();tfs=o["token_feature_scores"].cpu().numpy()
   for key,true,p,prob,raw,weights,af,apm,am,rp,ri,tf in zip(b["key"],b["evaluation_label"].tolist(),pred.tolist(),probs.tolist(),b["raw"].numpy(),cw,afs,aps,ams,rps,ris,tfs):
    stats=channel_stats(raw);primary=int(np.argmax(weights));path=best_path(af,apm,am,state["graph"]);evidence=path[0]["node"] if path else "";support=evidence_support_channel(evidence,stats);names=state["graph"]["names_by_level"]["evidence"];retrieved=[{"node":names[int(i)],"probability":float(rp[int(i)])} for i in ri];fidx=names.index(evidence) if evidence in names else int(ri[0]);token_scores=tf[:,fidx] if tf.ndim==2 else tf.reshape(-1);top_tokens=np.argsort(token_scores)[-3:][::-1].tolist()
    results.append({"key":key,"true_index":true,"true_code":cfg.FAULTS[true][0],"pred_index":p,"pred_code":cfg.FAULTS[p][0],"correct":true==p,"probabilities":prob,"channel_weights":{f"CH{i+1}":float(v) for i,v in enumerate(weights)},"primary_channel":f"CH{primary+1}","primary_channel_statistics":stats[primary],"evidence_support_channel":f"CH{support+1}","evidence_support_statistics":stats[support],"all_channel_statistics":{f"CH{i+1}":v for i,v in enumerate(stats)},"retrieved_feature_nodes":retrieved,"supporting_signal_tokens":[{"token_index":int(i),"approx_point_range":[int(i*32),int(min(1023,(i+1)*32-1))],"score":float(token_scores[i])} for i in top_tokens],"ordered_reasoning_path":path})
 target_unlabeled=bool(conf.get("target_unlabeled_train_signals_used",False));metrics=core.metrics([r["true_index"] for r in results],[r["pred_index"] for r in results],cfg.FAULTS);metrics.update({"version":conf.get("version","FRKG_V2"),"source_conditions":conf["source_conditions"],"target_condition":a.target_condition,"repeat":a.repeat,"samples":len(results),"normalization":conf.get("normalization","source_zscore"),"target_training":target_unlabeled,"target_supervised_training":False,"target_unlabeled_adaptation":target_unlabeled,"strict_source_only_training":not target_unlabeled,"target_reasoning_masked":True,"target_reasoning_loaded":False,"target_labels_used_for_model_input":False,"target_labels_used_for_model_selection":False,"target_labels_used_for_metrics_only":True,"target_statistics_recomputed":False,"target_normalization_statistics_recomputed":False,"reasoning_supervision":conf.get("reasoning_supervision","structured"),"reasoning_uses_class_labels":conf.get("reasoning_uses_class_labels",True),"classification_uses_only_z_reason":conf["classification_uses_only_z_reason"],"dynamic_subgraph_retrieval":conf.get("dynamic_subgraph_retrieval",False),"token_level_signal_knowledge_cross_attention":conf.get("token_level_signal_knowledge_cross_attention",False)});out=model_dir/f"infer_{'+'.join(conf['source_conditions'])}_to_{a.target_condition}_{a.repeat}";out.mkdir(parents=True,exist_ok=True);(out/"metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
 with (out/"predictions_with_evidence_paths.jsonl").open("w",encoding="utf-8") as f:
  for r in results:f.write(json.dumps(r,ensure_ascii=False)+"\n")
 with (out/"predictions.csv").open("w",newline="",encoding="utf-8-sig") as f:w=csv.DictWriter(f,fieldnames=["key","true_code","pred_code","correct","primary_channel"]);w.writeheader();w.writerows([{k:r[k] for k in w.fieldnames} for r in results])
 print(json.dumps(metrics,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
