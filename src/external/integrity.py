"""Immutable CSV snapshots and clock-independent hash verification."""
import hashlib,json
from pathlib import Path
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_new(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8",newline="") as f:f.write(data)
def verify(path,expected):
    if digest(path)!=expected: raise ValueError("Hash mismatch: "+str(path))
def save_json(path,value): write_new(path,json.dumps(value,ensure_ascii=False,indent=2)+"\n")
