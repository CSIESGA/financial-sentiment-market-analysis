"""Paired row alignment and exact McNemar test."""
from scipy.stats import binomtest

def align(a,b):
    cols=["row_id","sentiment"]
    if not a.row_id.is_unique or not b.row_id.is_unique or not a[cols].reset_index(drop=True).equals(b[cols].reset_index(drop=True)):
        raise ValueError("Paired row/label mismatch")

def paired(a,b):
    align(a,b)
    ac=a.prediction.eq(a.sentiment);bc=b.prediction.eq(b.sentiment)
    x=int((ac&~bc).sum()); y=int((~ac&bc).sum())
    return dict(both_correct=int((ac&bc).sum()),a_only=x,b_only=y,both_wrong=int((~ac&~bc).sum()),mcnemar_exact_p=float(binomtest(x,x+y,.5).pvalue) if x+y else 1.)

