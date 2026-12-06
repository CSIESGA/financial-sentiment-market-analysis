"""Create an allowlisted private Colab ZIP after full local integrity verification."""
import zipfile
from .config import ROOT
from .dataset import audit
def run():
    audit(local=True)
    out=ROOT/"artifacts/model_c_input.zip"
    out.parent.mkdir(exist_ok=True)
    names=["src/__init__.py","src/data/__init__.py","src/data/data_utils.py","src/data/preprocessing.py","src/data/integrity.py","src/evaluation/paired.py",
           "src/evaluation/__init__.py","src/evaluation/metrics.py","results/preprocessing_summary.json",
           "data/processed/train.csv","data/processed/validation.csv","data/processed/split_manifest.csv"]
    names += [str(p.relative_to(ROOT)) for p in (ROOT/"src/model_c").glob("*.py")]
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
        for n in names: z.write(ROOT/n,n)
    print(out)
if __name__=="__main__": run()
