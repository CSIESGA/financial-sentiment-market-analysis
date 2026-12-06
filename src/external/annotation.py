"""Strict annotation batching, blind human audit, agreement and final labels."""
import argparse,json
from pathlib import Path
import pandas as pd
from sklearn.metrics import confusion_matrix
from .config import *
from .integrity import digest,verify,save_json,write_new
PROMPT=ROOT/"docs/external/annotation_v1.md"
def export(dataset,out,prompt=PROMPT):
    dataset=Path(dataset);out=Path(out);prompt=Path(prompt)
    manifest=json.loads((dataset.parent/"manifest.json").read_text())
    verify(dataset,manifest["files"][dataset.name])
    frame=pd.read_csv(dataset,dtype=str)
    if not frame.news_id.is_unique: raise ValueError("Duplicate news IDs")
    out.mkdir(parents=True,exist_ok=False)
    files={}
    for i,start in enumerate(range(0,len(frame),BATCH_SIZE),1):
        name=f"batch_{i:02d}.json"
        records=frame.iloc[start:start+BATCH_SIZE][["news_id","headline"]].to_dict("records")
        save_json(out/name,records);files[name]=digest(out/name)
    write_new(out/"prompt.md",prompt.read_text(encoding="utf-8"))
    save_json(out/"manifest.json",dict(dataset_sha256=digest(dataset),prompt_sha256=digest(out/"prompt.md"),files=files,batch_size=BATCH_SIZE))
def parse(records, expected):
    if not isinstance(records,list): raise ValueError("Expected JSON array")
    ids=[]; rows=[]
    for row in records:
        if not isinstance(row,dict) or set(row)!={"news_id","label","ambiguous_flag","short_reason"}: raise ValueError("Invalid fields")
        if not isinstance(row["news_id"],str) or row["label"] not in LABELS or type(row["ambiguous_flag"]) is not bool or not isinstance(row["short_reason"],str) or not row["short_reason"].strip(): raise ValueError("Invalid annotation")
        ids.append(row["news_id"]);rows.append(row)
    if len(ids)!=len(set(ids)) or set(ids)!=set(expected): raise ValueError("Missing/extra/duplicate IDs")
    return pd.DataFrame(rows).set_index("news_id").loc[list(expected)].reset_index()
def import_batches(directory):
    directory=Path(directory);m=json.loads((directory/"manifest.json").read_text())
    verify(directory/"prompt.md",m["prompt_sha256"])
    metadata=json.loads((directory/"annotation_metadata.json").read_text())
    required={"provider","model","annotation_date","temperature","seed","retry_log"}
    if not required<=set(metadata) or any(metadata[k] is None for k in required): raise ValueError("Missing annotation provenance")
    rows=[]; hashes={}
    for name,sha in m["files"].items():
        verify(directory/name,sha)
        expected=[r["news_id"] for r in json.loads((directory/name).read_text(encoding="utf-8"))]
        output=directory/name.replace(".json","_output.json")
        rows.append(parse(json.loads(output.read_text(encoding="utf-8-sig")),expected))
        hashes[output.name]=digest(output)
    result=pd.concat(rows,ignore_index=True)
    if not result.news_id.is_unique: raise ValueError("Cross-batch duplicate")
    write_new(directory/"llm_labels.csv",result.to_csv(index=False))
    save_json(directory/"import_receipt.json",dict(outputs=hashes,metadata_sha256=digest(directory/"annotation_metadata.json"),labels_sha256=digest(directory/"llm_labels.csv"),batch_manifest_sha256=digest(directory/"manifest.json")))
    return result
def audit_selection(labels,pilot=False):
    if not labels.news_id.is_unique or not labels.label.isin(LABELS).all(): raise ValueError("Invalid labels")
    ordered=labels.sort_values("news_id")
    random_ids=set(ordered.sample(n=len(ordered) if pilot else min(AUDIT_N,len(ordered)),random_state=SEED).news_id)
    ambiguous=set(ordered.loc[ordered.ambiguous_flag,"news_id"])
    return pd.DataFrame([dict(news_id=i,random_audit=i in random_ids,ambiguous_review=i in ambiguous) for i in sorted(random_ids|ambiguous)])
def prepare_review(dataset,directory,pilot=False):
    directory=Path(directory);dataset=Path(dataset)
    manifest=json.loads((directory/"manifest.json").read_text())
    verify(dataset,manifest["dataset_sha256"])
    receipt=json.loads((directory/"import_receipt.json").read_text())
    verify(directory/"llm_labels.csv",receipt["labels_sha256"])
    labels=pd.read_csv(directory/"llm_labels.csv")
    news=pd.read_csv(dataset,dtype=str)
    if set(labels.news_id)!=set(news.news_id): raise ValueError("Dataset alignment")
    selection=audit_selection(labels,pilot)
    blind=selection[["news_id"]].merge(news[["news_id","headline"]],validate="one_to_one")
    blind["human_label"]="";blind["adjudication_notes"]=""
    write_new(directory/"human_blind.csv",blind.to_csv(index=False))
    write_new(directory/"review_selection.csv",selection.to_csv(index=False))
    save_json(directory/"review_receipt.json",dict(selection_sha256=digest(directory/"review_selection.csv"),blind_inputs=blind[["news_id","headline"]].to_dict("records")))
def agreement(a,b):
    if len(a)!=len(b) or not len(a): raise ValueError("Empty or mismatched agreement")
    if not set(a)<=set(LABELS) or not set(b)<=set(LABELS): raise ValueError("Invalid agreement labels")
    matrix=confusion_matrix(a,b,labels=LABELS)
    observed=float(matrix.trace()/matrix.sum())
    expected=float((matrix.sum(0)*matrix.sum(1)).sum()/matrix.sum()**2)
    return dict(n=len(a),observed=observed,expected=expected,kappa=(observed-expected)/(1-expected) if expected<1 else None,confusion=matrix.tolist(),per_class={label:float(2*matrix[i,i]/(matrix[i,:].sum()+matrix[:,i].sum())) if matrix[i,:].sum()+matrix[:,i].sum() else None for i,label in enumerate(LABELS)})
def finalize(directory):
    directory=Path(directory)
    receipt=json.loads((directory/"import_receipt.json").read_text())
    verify(directory/"llm_labels.csv",receipt["labels_sha256"])
    labels=pd.read_csv(directory/"llm_labels.csv")
    sel=pd.read_csv(directory/"review_selection.csv")
    expected=audit_selection(labels,pilot=len(labels)==PILOT_N)
    if not sel.equals(expected): raise ValueError("Review selection changed")
    review=json.loads((directory/"review_receipt.json").read_text())
    verify(directory/"review_selection.csv",review["selection_sha256"])
    human=pd.read_csv(directory/"human_blind.csv",dtype=str,keep_default_na=False)
    if human[["news_id","headline"]].to_dict("records")!=review["blind_inputs"]: raise ValueError("Blind review inputs changed")
    if not human.news_id.is_unique or set(human.news_id)!=set(sel.news_id) or not human.human_label.isin(LABELS).all(): raise ValueError("Incomplete or invalid human reviews")
    final=labels.rename(columns={"label":"llm_1_label","short_reason":"llm_1_reason"}).merge(sel,on="news_id",how="left",validate="one_to_one").merge(human[["news_id","human_label","adjudication_notes"]],on="news_id",how="left",validate="one_to_one")
    final["human_reviewed"]=final.human_label.notna()
    for col in ("random_audit","ambiguous_review"):final[col]=final[col].eq(True)
    final["agreement_flag"]=final.human_label.eq(final.llm_1_label).where(final.human_reviewed)
    final["final_label"]=final.human_label.fillna(final.llm_1_label)
    final["annotation_source"]=final.human_reviewed.map({True:"human_verified",False:"llm_only"})
    audit=final[final.random_audit]
    metrics=agreement(audit.human_label,audit.llm_1_label)
    for name,frame in (("reference",final),("human_verified",final[final.human_reviewed]),("random_audit",audit),("difficult_cases",final[final.ambiguous_review])):
        write_new(directory/f"{name}.csv",frame.to_csv(index=False))
    save_json(directory/"final_manifest.json",dict(agreement=metrics,files={name:digest(directory/name) for name in ("reference.csv","human_verified.csv","random_audit.csv","difficult_cases.csv","human_blind.csv")}))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["export","import","review","finalize"]);p.add_argument("directory");p.add_argument("--dataset");p.add_argument("--pilot",action="store_true");p.add_argument("--prompt",default=str(PROMPT))
    a=p.parse_args()
    if a.action=="export":export(a.dataset,a.directory,a.prompt)
    elif a.action=="import":import_batches(a.directory)
    elif a.action=="review":prepare_review(a.dataset,a.directory,a.pilot)
    else:finalize(a.directory)
