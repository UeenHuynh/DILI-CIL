"""Collect a pre-specified ChEMBL hepatic target panel for knowledge-graph features.

Target/pathway selection is fixed here before DILI labels are read. Exact
InChIKey mapping is reused from the completed CYP ChEMBL cache, avoiding the
unstable bulk molecule REST filter.  Output contains assay evidence/pChEMBL
summaries, not DILI-derived fields.
"""
from __future__ import annotations
import argparse, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd, requests

PROJECT_ROOT=Path(__file__).resolve().parents[1]; API="https://www.ebi.ac.uk/chembl/api/data"
TARGETS={"pxr_nr1i2":"CHEMBL3401","car_nr1i3":"CHEMBL5503","fxr_nr1h4":"CHEMBL2047","ahr":"CHEMBL3201","ppara":"CHEMBL239"}
def path(value:str)->Path: p=Path(value); return p if p.is_absolute() else PROJECT_ROOT/p
def args():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('--mapping',default='data/external/compound_mapping.csv'); p.add_argument('--molecule-cache-dir',default='data/external/chembl_cyp_raw_batches'); p.add_argument('--cache-dir',default='data/external/chembl_hepatic_target_raw_batches'); p.add_argument('--output',default='features/external_chembl_hepatic_target_features.csv'); p.add_argument('--report',default='reports/chembl_hepatic_target_collection_qc.json'); p.add_argument('--batch-size',type=int,default=20); p.add_argument('--timeout',type=float,default=45); p.add_argument('--retries',type=int,default=5); p.add_argument('--min-interval',type=float,default=.2); return p.parse_args()
def request(session,endpoint,params,a):
 last=None
 for attempt in range(a.retries):
  try:
   r=session.get(f'{API}/{endpoint}.json',params=params,timeout=a.timeout)
   if r.status_code==200: time.sleep(a.min_interval); return r.json()
   last=f'HTTP {r.status_code}'
  except requests.RequestException as e: last=str(e)
  time.sleep(min(30.,2.**attempt))
 raise RuntimeError(f'{endpoint} failed after {a.retries} retries: {last}')
def ids_from_cache(directory:Path):
 out={}
 for file in directory.glob('*.json'):
  try: payload=json.loads(file.read_text())
  except Exception: continue
  for row in payload.get('molecules',[]):
   key=(row.get('molecule_structures') or {}).get('standard_inchi_key'); ident=row.get('molecule_chembl_id')
   if key and ident: out.setdefault(key,set()).add(ident)
 return out
def cache_file(directory:Path,ids:list[str]): return directory/f"batch_{hashlib.sha256(','.join(ids).encode()).hexdigest()[:16]}.json"
def activities(session,ids,cache,a):
 file=cache_file(cache,ids)
 if file.exists(): return json.loads(file.read_text())
 rows=[]; params={'molecule_chembl_id__in':','.join(ids),'target_chembl_id__in':','.join(TARGETS.values()),'limit':1000,'offset':0}
 while True:
  payload=request(session,'activity',params,a); page=payload.get('activities',[]); rows.extend(page)
  if not page or len(rows)>=payload.get('page_meta',{}).get('total_count',len(rows)): break
  params['offset']+=params['limit']
 file.write_text(json.dumps(rows)+'\n'); return rows
def main():
 a=args(); mapping=pd.read_csv(path(a.mapping)); required={'mol_id','inchikey','external_match_status'}
 if not required.issubset(mapping) or mapping.mol_id.duplicated().any(): raise ValueError('Mapping must include unique mol_id, inchikey, external_match_status')
 cache=path(a.cache_dir); cache.mkdir(parents=True,exist_ok=True); output,report=path(a.output),path(a.report); output.parent.mkdir(parents=True,exist_ok=True); report.parent.mkdir(parents=True,exist_ok=True)
 ids_by_key=ids_from_cache(path(a.molecule_cache_dir)); print(f'Reused {len(ids_by_key)} ChEMBL molecule mappings',flush=True)
 all_activities=[]; session=requests.Session(); keys=mapping.loc[mapping.external_match_status=='unique_inchikey','inchikey'].tolist()
 for number,start in enumerate(range(0,len(keys),a.batch_size),1):
  batch=keys[start:start+a.batch_size]; ids=sorted({item for key in batch for item in ids_by_key.get(key,set())})
  if ids: all_activities.extend(activities(session,ids,cache,a))
  print(f'batch={number} ids={len(ids)} activities={len(all_activities)}',flush=True)
 by_id={}
 for item in all_activities:
  if item.get('molecule_chembl_id') and item.get('target_chembl_id') in TARGETS.values(): by_id.setdefault(item['molecule_chembl_id'],[]).append(item)
 rows=[]
 for record in mapping.to_dict('records'):
  ids=sorted(ids_by_key.get(record.get('inchikey'),set())) if record['external_match_status']=='unique_inchikey' else []
  acts=[item for ident in ids for item in by_id.get(ident,[])]
  row={'mol_id':record['mol_id'],'inchikey':record.get('inchikey'),'external_match_status':record['external_match_status'],'hepatic_target_molecule_count':len(ids),'hepatic_target_match_status':'matched' if ids else record['external_match_status']}
  for name,target in TARGETS.items():
   values=[item for item in acts if item.get('target_chembl_id')==target]; pc=pd.to_numeric(pd.Series([item.get('pchembl_value') for item in values]),errors='coerce').dropna()
   row[f'{name}_activity_count']=len(values); row[f'{name}_has_activity']=int(bool(values)); row[f'{name}_pchembl_max']=float(pc.max()) if len(pc) else np.nan; row[f'{name}_missing']=int(not values)
  row['hepatic_target_any_activity']=int(any(row[f'{name}_has_activity'] for name in TARGETS)); rows.append(row)
 features=pd.DataFrame(rows); features.to_csv(output,index=False)
 qc={'source':'ChEMBL REST API','retrieved_at_utc':datetime.now(timezone.utc).isoformat(),'targets':TARGETS,'rows':len(features),'mapped_compounds':int((features.hepatic_target_molecule_count>0).sum()),'any_panel_activity':int(features.hepatic_target_any_activity.sum()),'per_target_activity':{name:int(features[f'{name}_has_activity'].sum()) for name in TARGETS},'raw_activity_rows':len(all_activities),'missingness_policy':'No activity evidence remains missing rather than being treated as an inactive target assay.'}; report.write_text(json.dumps(qc,indent=2)+'\n'); print(json.dumps(qc,indent=2),flush=True)
if __name__=='__main__': main()
