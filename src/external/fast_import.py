"""Split a single ChatGPT JSON response into immutable batch outputs."""
import json
from .config import DATA
from .annotation import parse
from .integrity import verify,save_json
def main():
    d=DATA/"annotations/formal-v1"
    m=json.loads((d/"manifest.json").read_text())
    batches={}
    for name,sha in m["files"].items():
        verify(d/name,sha)
        batches[name]=[r["news_id"] for r in json.loads((d/name).read_text(encoding='utf-8'))]
    rows=json.loads((d/"all_400_output.json").read_text(encoding="utf-8-sig"))
    parse(rows,[i for ids in batches.values() for i in ids])
    lookup={r["news_id"]:r for r in rows}
    for name,ids in batches.items():
        target=d/name.replace(".json","_output.json")
        if target.exists():
            if json.loads(target.read_text(encoding="utf-8-sig"))!=[lookup[i] for i in ids]:raise ValueError("Existing batch differs")
        else:save_json(target,[lookup[i] for i in ids])
    print("400 labels validated and split")
if __name__=="__main__":main()
