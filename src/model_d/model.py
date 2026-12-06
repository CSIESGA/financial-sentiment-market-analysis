"""Download a pinned safetensors snapshot; record hashes for offline validation."""
import hashlib
import json
import re
from .config import MODEL_ID, DIRECTORY

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def download():
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi().model_info(MODEL_ID)
    revision = info.sha
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Invalid revision")
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    path = DIRECTORY / revision
    snapshot_download(MODEL_ID, revision=revision, local_dir=path,
                      allow_patterns=["config.json","model.safetensors","tokenizer*","vocab.txt","special_tokens_map.json","README.md"])
    if not (path / "model.safetensors").is_file():
        raise ValueError("Safe weights unavailable")
    files = {p.name:digest(p) for p in path.iterdir() if p.is_file()}
    meta = dict(model_id=MODEL_ID, revision=revision, files=files)
    (DIRECTORY / "metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(json.dumps(meta,indent=2))

if __name__ == "__main__":
    download()
