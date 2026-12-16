from __future__ import annotations
import argparse,csv,importlib,json,pickle
from pathlib import Path
import numpy as np
cfg=importlib.import_module("00_frkg_config")

def read_csv(path:Path)->np.ndarray:
 with path.open("r",encoding="utf-8-sig",newline="") as f:
  reader=csv.reader(f);header=next(reader)
  missing=[ch for ch in ("Time",*cfg.CHANNELS) if ch not in header]
  if missing:raise ValueError(f"{path}缺少列：{missing}")
  cols=[header.index(ch) for ch in cfg.CHANNELS]
  values=np.asarray([[float(row[i]) for i in cols] for row in reader if row],np.float32)
 if values.ndim!=2 or values.shape[1]!=cfg.INPUT_CHANNELS:raise ValueError(f"{path}数据形状异常：{values.shape}")
 if not np.isfinite(values).all():raise ValueError(f"{path}含NaN或Inf")
 return values.T

def windows(signal:np.ndarray,size:int)->np.ndarray:
 count=signal.shape[1]//size
 return np.stack([signal[:,i*size:(i+1)*size] for i in range(count)]).astype(np.float32)

def save(path:Path,data:np.ndarray):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open("wb") as f:pickle.dump(data,f,protocol=pickle.HIGHEST_PROTOCOL)

def main():
 p=argparse.ArgumentParser(description="将斩波器连续CSV按1024点无重叠切窗，并按独立采集文件划分train/test.pkl")
 p.add_argument("--window-size",type=int,default=cfg.WINDOW_SIZE);p.add_argument("--train-captures",nargs="+",type=int,default=[1,2,3,4]);p.add_argument("--test-captures",nargs="+",type=int,default=[5]);p.add_argument("--repeat",default="R01");a=p.parse_args()
 if a.window_size!=cfg.WINDOW_SIZE:raise ValueError(f"模型配置要求window-size={cfg.WINDOW_SIZE}，当前为{a.window_size}")
 if set(a.train_captures)&set(a.test_captures):raise ValueError("train和test采集编号不能重叠")
 report={"raw_data_root":str(cfg.RAW_DATA_ROOT),"processed_data_root":str(cfg.DATA_ROOT),"window_size":a.window_size,"stride":a.window_size,"sampling_rate_hz":cfg.SAMPLING_RATE_HZ,"channels":list(cfg.CHANNELS),"train_captures":a.train_captures,"test_captures":a.test_captures,"long_csv_used":False,"split_policy":"采集文件1-4训练、5测试；不跨文件切分，避免相邻窗口泄漏","items":[]}
 for condition in cfg.CONDITIONS:
  for code,name in cfg.FAULTS:
   item={"condition":condition,"code":code}
   for split,captures in (("train",a.train_captures),("test",a.test_captures)):
    parts=[]
    for capture in captures:
     source=cfg.csv_path(code,condition,capture)
     if not source.exists():raise FileNotFoundError(source)
     parts.append(windows(read_csv(source),a.window_size))
    data=np.concatenate(parts);out=cfg.processed_path(code,name,condition,split,a.repeat);save(out,data);item[split]={"shape":list(data.shape),"output":str(out),"captures":captures};print(condition,code,split,data.shape,flush=True)
   report["items"].append(item)
 (cfg.DATA_ROOT/"preprocess_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
if __name__=="__main__":main()
