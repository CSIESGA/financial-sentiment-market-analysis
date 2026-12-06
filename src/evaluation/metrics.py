"""Common three-class metrics with explicit label order."""
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

LABELS = ['negative', 'neutral', 'positive']


def evaluate(y_true, y_pred):
    return dict(accuracy=accuracy_score(y_true,y_pred),
                macro_f1=f1_score(y_true,y_pred,labels=LABELS,average='macro',zero_division=0),
                weighted_f1=f1_score(y_true,y_pred,labels=LABELS,average='weighted',zero_division=0),
                per_class={k:v for k,v in classification_report(y_true,y_pred,labels=LABELS,
                    output_dict=True,zero_division=0).items() if k in LABELS},
                confusion_matrix=confusion_matrix(y_true,y_pred,labels=LABELS).tolist())
