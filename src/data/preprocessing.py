"""Deterministic preprocessing for the shared A/B/C benchmark."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from src.data.data_utils import read_raw, normalize

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
LABELS = {'negative', 'neutral', 'positive'}


def clean_and_split(raw_path):
    """Return cleaned splits and per-source-row audit; never mutate raw CSV.

    Same-label normalized duplicates keep earliest source ID; conflicting
    groups are excluded entirely. Text retains case, punctuation and numbers.
    """
    raw = read_raw(raw_path)
    if set(raw.sentiment) != LABELS or raw.group_key.eq('').any():
        raise ValueError('Unexpected label or blank text; review before splitting')
    conflicts = raw.groupby('group_key').sentiment.nunique()
    conflict_keys = conflicts[conflicts > 1].index
    conflict_mask = raw.group_key.isin(conflict_keys)
    valid = raw.loc[~conflict_mask].copy()
    duplicate_mask = valid.duplicated('group_key', keep='first')
    clean = valid.loc[~duplicate_mask].copy()
    clean['text'] = clean.text.map(lambda s: ' '.join(s.split()))
    clean['group_id'] = clean.group_key.map(lambda s: hashlib.sha256(s.encode('utf-8')).hexdigest())
    train, holdout = train_test_split(clean, test_size=.30, random_state=SEED, stratify=clean.sentiment)
    validation, test = train_test_split(holdout, test_size=.50, random_state=SEED, stratify=holdout.sentiment)
    splits = {name: frame[['row_id','sentiment','text','group_id']].sort_values('row_id').reset_index(drop=True) for name,frame in [('train',train),('validation',validation),('test',test)]}
    audit = raw[['row_id','sentiment']].copy()
    audit['status'] = 'retained'
    audit.loc[conflict_mask,'status'] = 'label_conflict'
    audit.loc[valid.index[duplicate_mask],'status'] = 'duplicate'
    audit['split'] = ''
    for name,frame in splits.items():
        audit.loc[audit.row_id.isin(frame.row_id),'split'] = name
    validate(splits,audit)
    return splits,audit


def validate(splits,audit):
    """Reject overlap, incomplete assignment, or missing classes."""
    combined = pd.concat(splits.values(),ignore_index=True)
    if not combined.row_id.is_unique or not combined.group_id.is_unique:
        raise ValueError('Overlapping row or normalized text groups')
    if set(combined.row_id) != set(audit.loc[audit.status=='retained','row_id']):
        raise ValueError('Retained ID mismatch')
    for name,frame in splits.items():
        if set(frame.sentiment) != LABELS:
            raise ValueError(f'Missing class in {name}')
        if set(frame.row_id) != set(audit.loc[audit.split==name,'row_id']):
            raise ValueError(f'Manifest mismatch for {name}')
        if not frame.group_id.eq(frame.text.map(lambda s: hashlib.sha256(normalize(s).encode('utf-8')).hexdigest())).all():
            raise ValueError('Grouping hash mismatch')


def run(raw_path, output_dir, summary_path):
    """Write deterministic UTF-8 CSVs, audit manifest and aggregate JSON."""
    raw_path,output_dir,summary_path=map(Path,(raw_path,output_dir,summary_path))
    digest=hashlib.sha256(raw_path.read_bytes()).hexdigest()
    splits,audit=clean_and_split(raw_path)
    output_dir.mkdir(parents=True,exist_ok=True)
    summary_path.parent.mkdir(parents=True,exist_ok=True)
    hashes={}
    for name,frame in {**splits,'split_manifest':audit}.items():
        path=output_dir/f'{name}.csv'
        frame.to_csv(path,index=False,encoding='utf-8',lineterminator='\n')
        hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    assert hashlib.sha256(raw_path.read_bytes()).hexdigest()==digest
    summary={'seed':SEED,'target_ratios':[.7,.15,.15],'raw_sha256':digest,'raw_rows':len(audit),'status_counts':audit.status.value_counts().to_dict(),'raw_class_counts':audit.sentiment.value_counts().to_dict(),'splits':{name:{'rows':len(frame),'class_counts':frame.sentiment.value_counts().to_dict()} for name,frame in splits.items()},'output_sha256':hashes}
    summary_path.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=ROOT/'data/raw/all-data.csv')
    parser.add_argument('--output',type=Path,default=ROOT/'data/processed')
    parser.add_argument('--summary',type=Path,default=ROOT/'results/preprocessing_summary.json')
    args=parser.parse_args()
    print(json.dumps(run(args.raw,args.output,args.summary),indent=2))
