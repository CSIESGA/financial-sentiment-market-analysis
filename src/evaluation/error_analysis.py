"""Aggregate coefficient and error diagnostics; row-level data stays private."""
import pandas as pd
from src.evaluation.metrics import LABELS


def coefficients(model, n=12):
    names=model['tfidf'].get_feature_names_out()
    return {label:[{'term':str(names[i]),'coefficient':float(row[i])}
                   for i in row.argsort()[-n:][::-1]]
            for label,row in zip(model.classes_,model['lr'].coef_)}


def prediction_rows(model, frame):
    out=frame[['row_id','sentiment','text']].copy()
    out['prediction']=model.predict(frame.text)
    probs=model.predict_proba(frame.text)
    for i,label in enumerate(model.classes_):
        out['p_'+label]=probs[:,i]
    out['confidence']=probs.max(axis=1)
    return out


def error_summary(rows):
    errors=rows[rows.sentiment!=rows.prediction]
    return {'count':len(errors),'mean_error_confidence':float(errors.confidence.mean()) if len(errors) else None,
            'pairs':[{ 'actual':a,'predicted':b,'count':int(n)}
                     for (a,b),n in errors.groupby(['sentiment','prediction']).size().items()]}
