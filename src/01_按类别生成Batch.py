from __future__ import annotations
import argparse,importlib,json,pickle
from pathlib import Path
import numpy as np
cfg=importlib.import_module("00_frkg_config")

def load_pkl(path:Path)->np.ndarray:
 with path.open("rb") as f:data=pickle.load(f)
 data=np.asarray(data,np.float32)
 if data.ndim!=3 or data.shape[1:]!=(cfg.INPUT_CHANNELS,cfg.WINDOW_SIZE):raise ValueError(f"应为[N,{cfg.INPUT_CHANNELS},{cfg.WINDOW_SIZE}]：{path}，实际{data.shape}")
 return data

def save_pkl(path:Path,value:np.ndarray):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open("wb") as f:pickle.dump(value,f,protocol=pickle.HIGHEST_PROTOCOL)

def main():
 p=argparse.ArgumentParser(description="从预处理后的train.pkl/test.pkl按原顺序生成FRKG小样本Batch")
 p.add_argument("--condition",default="S3",choices=cfg.CONDITIONS);p.add_argument("--repeat",default="R01");p.add_argument("--train-count",type=int,default=80);p.add_argument("--test-count",type=int,default=20);p.add_argument("--samples-per-batch",type=int,default=10);a=p.parse_args()
 if a.train_count%a.samples_per_batch or a.test_count%a.samples_per_batch:raise ValueError("train-count和test-count必须能被samples-per-batch整除")
 out=cfg.BATCH_ROOT/f"LLM_Batches_{a.condition}_{a.repeat}";summary={};counts={"train":a.train_count,"test":a.test_count}
 for split,count in counts.items():
  summary[split]={}
  for label,(code,name) in enumerate(cfg.FAULTS):
   source=cfg.processed_path(code,name,a.condition,split,a.repeat);data=load_pkl(source)
   if len(data)<count:raise ValueError(f"{source}不足{count}个样本")
   selected=data[:count];class_dir=out/split/f"class_{label:02d}";answers={}
   for batch_no,start in enumerate(range(0,count,a.samples_per_batch),1):
    batch=selected[start:start+a.samples_per_batch];batch_dir=class_dir/f"batch_{batch_no:02d}";ids=[f"sample_{i:03d}" for i in range(start+1,start+len(batch)+1)]
    for sid,sample in zip(ids,batch):
     for ci,ch in enumerate(cfg.CHANNELS):save_pkl(batch_dir/"channels"/ch/f"{sid}.pkl",sample[ci])
     answers[sid]={"class_index":label,"class_code":code,"class_name":name}
    metadata={"condition":a.condition,"repeat":a.repeat,"split":split,"batch":batch_no,"batch_shape":list(batch.shape),"sample_ids":ids,"source_file":str(source),"source_indices":list(range(start,start+len(batch))),"shuffled":False,"sample_shape_per_channel":[cfg.WINDOW_SIZE]}
    (batch_dir/"metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
   class_dir.mkdir(parents=True,exist_ok=True);(class_dir/"answers.json").write_text(json.dumps(answers,ensure_ascii=False,indent=2),encoding="utf-8");summary[split][f"class_{label:02d}"]={"hidden_code":code,"source":str(source),"selected_shape":list(selected.shape),"batches":count//a.samples_per_batch,"shuffled":False}
 manifest={"condition":a.condition,"repeat":a.repeat,"classes":len(cfg.FAULTS),"channels":list(cfg.CHANNELS),"samples_per_class":counts,"samples_per_batch":a.samples_per_batch,"total_samples":{"train":a.train_count*len(cfg.FAULTS),"test":a.test_count*len(cfg.FAULTS),"all":(a.train_count+a.test_count)*len(cfg.FAULTS)},"shuffled":False,"rule":"分别取train.pkl/test.pkl前N条，保持原顺序且类别不混合","details":summary};out.mkdir(parents=True,exist_ok=True);(out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8");print(json.dumps({"output":str(out),"total_samples":manifest["total_samples"]},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
