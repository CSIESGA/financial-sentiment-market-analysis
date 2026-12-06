"""Frozen sentence encoder; resolve and record immutable upstream revision."""
import time
import re
from pathlib import Path

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384

class Encoder:
    def __init__(self, revision=None, cache_dir=None, batch_size=32):
        import torch
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer
        from importlib.metadata import version
        torch.set_num_threads(1)
        start = time.perf_counter()
        options = dict(repo_id=MODEL_ID, revision=revision, cache_dir=cache_dir,
                       allow_patterns=["*.json", "*.txt", "model.safetensors", "*.model"])
        try:
            snapshot = Path(snapshot_download(**options, local_files_only=True))
        except Exception:
            snapshot = Path(snapshot_download(**options))
        resolved = snapshot.name
        if not re.fullmatch(r"[0-9a-f]{40}", resolved):
            raise ValueError("Expected immutable snapshot revision")
        self.model = SentenceTransformer(str(snapshot), device="cpu", trust_remote_code=False, model_kwargs={"use_safetensors": True})
        self.model.eval()
        self.model.requires_grad_(False)
        if any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("Encoder is not frozen")
        self.batch_size = batch_size
        pooling = self.model[1].get_config_dict()
        mode = pooling.get("pooling_mode")
        if mode is not None:
            mean_only = mode == "mean" or mode == ["mean"] or mode == ("mean",)
        else:
            mean_only = bool(pooling.get("pooling_mode_mean_tokens")) and not any(
                v for k,v in pooling.items() if k.startswith("pooling_mode_") and k != "pooling_mode_mean_tokens")
        if not mean_only:
            raise ValueError("Unexpected pooling configuration")
        if self.model.get_sentence_embedding_dimension() != DIM:
            raise ValueError("Unexpected encoder dimension")
        self.settings = dict(model_id=MODEL_ID, revision=resolved, dimension=DIM,
            batch_size=batch_size, normalize=True, device="cpu", max_length=self.model.max_seq_length,
            pooling=pooling, versions={p:version(p) for p in ("torch","transformers","sentence-transformers")})
        self.encoder_bytes = sum(p.stat().st_size for p in snapshot.rglob("*") if p.is_file() and p.suffix in {".json",".txt",".safetensors",".model"})
        self.load_seconds = time.perf_counter()-start

    def encode(self, texts, normalize=True):
        import torch
        with torch.inference_mode():
            return self.model.encode(list(texts), batch_size=self.batch_size,
                normalize_embeddings=normalize, convert_to_numpy=True, show_progress_bar=False)

    def token_lengths(self, texts):
        tokenizer = self.model.tokenizer
        return [len(ids) for start in range(0,len(texts),self.batch_size)
                for ids in tokenizer(texts[start:start+self.batch_size], truncation=False,
                                     padding=False, add_special_tokens=True)["input_ids"]]
