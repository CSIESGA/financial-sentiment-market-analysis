import csv, hashlib, re, unicodedata
from pathlib import Path

def normalize(text):
    """Conservative grouping key; preserve punctuation, numbers and negation."""
    return ' '.join(unicodedata.normalize('NFC', text).split()).casefold()

def read_raw(path):
    """Read headerless cp1252 CSV with stable source record IDs; reject malformed rows."""
    import pandas as pd
    with Path(path).open(encoding='cp1252', newline='') as f:
        rows = list(csv.reader(f, strict=True))
    if any(len(row) != 2 for row in rows):
        raise ValueError('Expected exactly two columns')
    df = pd.DataFrame(rows, columns=['sentiment','text'])
    df.insert(0,'row_id',range(1,len(df)+1))
    df['group_key'] = df.text.map(normalize)
    return df

def tokens(text):
    """Descriptive lexical tokens, not model tokenizer; keep contractions and financial symbols."""
    return re.findall(r"\d+(?:[.,]\d+)*|[^\W\d_]+(?:['’][^\W\d_]+)*|[^\w\s]", text.casefold(), re.UNICODE)
