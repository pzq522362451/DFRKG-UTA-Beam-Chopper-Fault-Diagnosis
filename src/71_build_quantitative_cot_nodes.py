from __future__ import annotations
import argparse,importlib,json,pickle,re
import numpy as np
cfg=importlib.import_module("00_frkg_config")

def safe(x):return re.sub(r"[^a-z0-9]+","_",x.lower()).strip("_")
def features(path):
 with open(path,"rb") as f:x=np.asarray(pickle.load(f),np.float64).reshape(-1)
 x=x-x.mean();n=len(x);fs=cfg.SAMPLING_RATE_HZ;power=np.abs(np.fft.rfft(x))**2+1e-18;freq=np.fft.rfftfreq(n,1/fs);total=power[1:].sum();bands=[power[(freq>0)&(freq<=1000)].sum()/total,power[(freq>1000)&(freq<=4000)].sum()/total,power[freq>4000].sum()/total];centroid=float((freq[1:]*power[1:]).sum()/total)
 ac=np.correlate(x,x,mode="full")[n-1:];lo,hi=4,min(256,len(ac)-1);lag=lo+int(np.argmax(ac[lo:hi+1]));period_ms=1000*lag/fs;h=np.zeros(n);h[0]=1;h[1:(n+1)//2]=2
 if n%2==0:h[n//2]=1
 env=np.abs(np.fft.ifft(np.fft.fft(x)*h));env_cv=float(env.std()/(env.mean()+1e-12));seg=np.sqrt(np.mean(x[:(n//8)*8].reshape(8,-1)**2,axis=1));trend=float(np.polyfit(np.arange(8),seg/(seg.mean()+1e-12),1)[0]);rms_cv=float(seg.std()/(seg.mean()+1e-12));return{"band":int(np.argmax(bands)),"centroid_hz":centroid,"impact_period_ms":period_ms,"envelope_cv":env_cv,"amplitude_trend":trend,"segment_rms_cv":rms_cv}
def interval_node(name,value,cuts,unit):
 q1,q2=cuts
 if value<=q1:label,lo,hi="low",float("-inf"),q1
 elif value<=q2:label,lo,hi="mid",q1,q2
 else:label,lo,hi="high",q2,float("inf")
 lo_text="neg_inf" if not np.isfinite(lo) else f"{lo:.3g}";hi_text="inf" if not np.isfinite(hi) else f"{hi:.3g}";return safe(f"{name}_{label}_{lo_text}_{hi_text}_{unit}")
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--source-conditions",nargs="+",required=True,choices=cfg.CONDITIONS);ap.add_argument("--repeat",default="R01");ap.add_argument("--variant",default="quant_v1");a=ap.parse_args();rows={};values=[]
 for c in sorted(set(a.source_conditions)):
  p=cfg.ARTIFACT_ROOT/"structured"/f"{c}_{a.repeat}"/"train_structured.jsonl";rs=[json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
  for r in rs:r["quantitative_features"]=features(r["sample_pkl"]);values.append(r["quantitative_features"])
  rows[c]=rs
 keys=["centroid_hz","impact_period_ms","envelope_cv","amplitude_trend","segment_rms_cv"];cuts={k:np.quantile([v[k] for v in values],[1/3,2/3]).tolist() for k in keys};bands=["spectrum_low_0_1000_hz_dominant","spectrum_mid_1000_4000_hz_dominant","spectrum_high_4000_10000_hz_dominant"];units={"centroid_hz":"hz","impact_period_ms":"ms","envelope_cv":"ratio","amplitude_trend":"slope","segment_rms_cv":"ratio"}
 for c,rs in rows.items():
  out=cfg.ARTIFACT_ROOT/"structured"/a.variant/f"{c}_{a.repeat}";out.mkdir(parents=True,exist_ok=True)
  with (out/"train_structured.jsonl").open("w",encoding="utf-8") as f:
   for r in rs:
    q=r["quantitative_features"];nodes=[bands[q["band"]]]+[interval_node(k,q[k],cuts[k],units[k]) for k in keys];r["nodes"]["evidence"]=sorted(set(r["nodes"]["evidence"]+nodes));r["edges"]+= [[n,p] for n in nodes for p in r["nodes"]["phenomenon"]];r["edges"]=[list(x) for x in sorted(set(map(tuple,r["edges"])))];f.write(json.dumps(r,ensure_ascii=False)+"\n")
 report={"variant":a.variant,"source_conditions":sorted(rows),"repeat":a.repeat,"sampling_rate_hz":cfg.SAMPLING_RATE_HZ,"window_size":cfg.WINDOW_SIZE,"source_only":True,"quantile_cuts":cuts,"band_nodes":bands,"samples":len(values)};base=cfg.ARTIFACT_ROOT/"structured"/a.variant;base.mkdir(parents=True,exist_ok=True);(base/"quantitative_thresholds.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8");print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
