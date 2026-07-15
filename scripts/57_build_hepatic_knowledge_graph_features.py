"""Project compound--target--pathway--liver-process graph evidence into features.

Edges are a fixed, label-free biological schema. Compound-to-target weights come
only from ChEMBL activity evidence and compound-to-mitochondrial-process weights
from ToxCast. The resulting pathway scores can be evaluated with train-fold
imputation; no DILI label or DILI clinical signal enters this graph.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
PROJECT_ROOT=Path(__file__).resolve().parents[1]
PATHWAYS={'xenobiotic_metabolism':['cyp1a2','cyp2c9','cyp2d6','cyp3a4','pxr_nr1i2','car_nr1i3','ahr'],'bile_acid_transport':['bsep','fxr_nr1h4'],'lipid_mitochondrial_homeostasis':['ppara','toxcast_mito']}
def p(v): x=Path(v); return x if x.is_absolute() else PROJECT_ROOT/x
def args():
 a=argparse.ArgumentParser(description=__doc__); a.add_argument('--base',default='features/merged_dili_padel_fingerprints_16092_ml_ready.csv'); a.add_argument('--cyp',default='features/external_chembl_cyp_features.csv'); a.add_argument('--bsep',default='features/external_chembl_bsep_features.csv'); a.add_argument('--targets',default='features/external_chembl_hepatic_target_features.csv'); a.add_argument('--mito',default='features/external_toxcast_mito_features.csv'); a.add_argument('--output',default='features/external_hepatic_knowledge_graph_features.csv'); a.add_argument('--manifest',default='reports/hepatic_knowledge_graph_feature_manifest.json'); return a.parse_args()
def aligned(base,table): return table.set_index('mol_id').loc[base.mol_id].reset_index(drop=True)
def main():
 a=args(); base=pd.read_csv(p(a.base),usecols=['mol_id']); cyp,bsep,target,mito=[aligned(base,pd.read_csv(p(item))) for item in [a.cyp,a.bsep,a.targets,a.mito]]
 out=pd.DataFrame({'mol_id':base.mol_id})
 for pathway,nodes in PATHWAYS.items():
  values=[]
  for node in nodes:
   if node.startswith('cyp'): values.append(cyp[f'{node}_has_activity'].to_numpy(float))
   elif node=='bsep': values.append(bsep['bsep_has_activity'].to_numpy(float))
   elif node=='toxcast_mito': values.append(mito['toxcast_mito_any_hit'].fillna(0).to_numpy(float))
   else: values.append(target[f'{node}_has_activity'].to_numpy(float))
  matrix=np.column_stack(values); out[f'kg_{pathway}_active_target_count']=matrix.sum(axis=1); out[f'kg_{pathway}_any_evidence']=(matrix.sum(axis=1)>0).astype(int); out[f'kg_{pathway}_evidence_fraction']=matrix.mean(axis=1)
 out['kg_total_active_target_count']=out.filter(like='_active_target_count').sum(axis=1); out['kg_total_pathways_with_evidence']=out.filter(like='_any_evidence').sum(axis=1)
 output,manifest=p(a.output),p(a.manifest); output.parent.mkdir(parents=True,exist_ok=True); manifest.parent.mkdir(parents=True,exist_ok=True); out.to_csv(output,index=False)
 info={'schema':PATHWAYS,'rows':len(out),'features':[x for x in out if x!='mol_id'],'note':'Fixed pathway graph schema; features are evidence aggregates, no DILI label included.'}; manifest.write_text(json.dumps(info,indent=2)+'\n'); print(json.dumps(info,indent=2),flush=True)
if __name__=='__main__': main()
