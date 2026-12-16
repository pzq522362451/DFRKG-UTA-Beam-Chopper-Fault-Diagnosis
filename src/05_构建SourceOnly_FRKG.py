from __future__ import annotations
import argparse,hashlib,importlib,json,random
from collections import Counter,defaultdict
import numpy as np,torch
cfg=importlib.import_module("00_frkg_config")

def main():
 ap=argparse.ArgumentParser(description="构建V2分层Source-only FRKG")
 ap.add_argument("--source-conditions",nargs="+",default=["S1","S2"],choices=cfg.CONDITIONS);#手动
 ap.add_argument("--target-condition",default="S3",choices=cfg.CONDITIONS);#手动
 ap.add_argument("--repeat",default="R01");
 ap.add_argument("--run-name",default="S1_S2_to_S3");#手动
 ap.add_argument("--graph-type",choices=["llm","expert","random"],default="llm");
 ap.add_argument("--seed",type=int,default=42);ap.add_argument("--structured-variant",default="");a=ap.parse_args()
 sources=sorted(set(a.source_conditions))
 if a.target_condition in sources:raise ValueError("Source-only违规：Target不能进入Source列表")
 rows=[];source_files=[]
 if a.graph_type=="llm":
  for condition in sources:
   p=cfg.ARTIFACT_ROOT/"structured"/a.structured_variant/f"{condition}_{a.repeat}"/"train_structured.jsonl" if a.structured_variant else cfg.ARTIFACT_ROOT/"structured"/f"{condition}_{a.repeat}"/"train_structured.jsonl"
   if not p.exists():raise FileNotFoundError(p)
   current=[json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
   if any(r["condition"]!=condition for r in current):raise RuntimeError(f"{p}中存在其他工况")
   rows+=current;source_files.append(p)
 names={level:sorted(set(cfg.ONTOLOGY[level])|{n for r in rows for n in r["nodes"][level]}) for level in cfg.LEVELS};node_names=sum((names[x] for x in cfg.LEVELS),[]);node_to_id={n:i for i,n in enumerate(node_names)};local={level:{n:i for i,n in enumerate(names[level])} for level in cfg.LEVELS}
 edge_counts=Counter();source_counts=Counter();condition_edges=defaultdict(set);node_counts=Counter()
 for r in rows:
  node_counts.update(set(sum(r["nodes"].values(),[])))
  for s,t in r["edges"]:edge_counts[(s,t)]+=1;source_counts[s]+=1;condition_edges[r["condition"]].add((s,t))
 expert=[(s,t) for s,ts in cfg.EDGE_PRIORS.items() for t in ts if s in node_to_id and t in node_to_id]
 if a.graph_type=="llm":edges=sorted(edge_counts)
 elif a.graph_type=="expert":edges=sorted(expert)
 else:
  rng=random.Random(a.seed);groups=defaultdict(list)
  for s,t in expert:
   sl=next(x for x in cfg.LEVELS if s in names[x]);tl=next(x for x in cfg.LEVELS if t in names[x]);groups[(sl,tl)].append((s,t))
  edges=[]
  for group in groups.values():
   targets=[t for _,t in group];rng.shuffle(targets);edges += [(pair[0],target) for pair,target in zip(group,targets)]
 fp=np.zeros((len(names["evidence"]),len(names["phenomenon"])),np.float32);pm=np.zeros((len(names["phenomenon"]),len(names["mechanism"])),np.float32);edge_table=[]
 for s,t in sorted(edges):
  observed=edge_counts[(s,t)];frequency=observed/max(source_counts[s],1) if a.graph_type=="llm" else 1.;consistency=sum((s,t) in condition_edges[c] for c in sources)/len(sources) if a.graph_type=="llm" else 1.;weight=max(frequency*(.5+.5*consistency),1e-3)
  if s in local["evidence"] and t in local["phenomenon"]:fp[local["evidence"][s],local["phenomenon"][t]]=weight
  elif s in local["phenomenon"] and t in local["mechanism"]:pm[local["phenomenon"][s],local["mechanism"][t]]=weight
  else:continue
  edge_table.append({"source":s,"target":t,"count":observed,"frequency":frequency,"cross_source_consistency":consistency,"weight":weight})
 for s,ts in cfg.EDGE_PRIORS.items():
  for t in ts:
   if s in local["evidence"] and t in local["phenomenon"] and fp[local["evidence"][s]].sum()==0:fp[local["evidence"][s],local["phenomenon"][t]]=1e-3
   if s in local["phenomenon"] and t in local["mechanism"] and pm[local["phenomenon"][s]].sum()==0:pm[local["phenomenon"][s],local["mechanism"][t]]=1e-3
 fp/=np.maximum(fp.sum(1,keepdims=True),1e-8);pm/=np.maximum(pm.sum(1,keepdims=True),1e-8)
 out=cfg.ARTIFACT_ROOT/"graphs"/a.run_name;out.mkdir(parents=True,exist_ok=True)
 table=[{"id":node_to_id[n],"name":n,"level":level,"source_count":node_counts[n]} for level in cfg.LEVELS for n in names[level]]
 (out/"node_table.json").write_text(json.dumps(table,ensure_ascii=False,indent=2),encoding="utf-8");(out/"edge_table.json").write_text(json.dumps(edge_table,ensure_ascii=False,indent=2),encoding="utf-8")
 graph={"node_names":node_names,"node_to_id":node_to_id,"names_by_level":names,"level_ids":{x:[node_to_id[n] for n in names[x]] for x in cfg.LEVELS},"num_classes":len(cfg.FAULTS),"adj_feature_phenomenon":torch.from_numpy(fp),"adj_phenomenon_mechanism":torch.from_numpy(pm)};torch.save(graph,out/"graph.pt")
 digest=hashlib.sha256("".join(p.read_text(encoding="utf-8") for p in source_files).encode()).hexdigest();report={"version":"FRKG_V2","run_name":a.run_name,"graph_type":a.graph_type,"source_conditions":sources,"target_condition":a.target_condition,"target_data_used":False,"reasoning_samples_used":a.graph_type=="llm","label_derived_reasoning_used":a.graph_type=="llm","knowledge_source":"Source sample reasoning" if a.graph_type=="llm" else "fixed expert ontology only","fault_state_nodes_included":False,"num_classes":len(cfg.FAULTS),"source_files":[str(p) for p in source_files],"source_sha256":digest,"samples":len(rows),"nodes_by_level":{k:len(v) for k,v in names.items()},"edges":len(edge_table),"weighting":"source frequency × cross-source consistency" if a.graph_type=="llm" else "fixed expert prior"};(out/"graph_config.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8");print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
