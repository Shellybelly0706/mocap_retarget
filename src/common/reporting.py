"""JSON-safe reports and finite-observation summary statistics."""
import json
from pathlib import Path

import numpy as np


def write_json(path,value):
    def clean(x):
        if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,(tuple,list,np.ndarray)):return [clean(v) for v in x]
        if isinstance(x,(np.integer,)):return int(x)
        if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
        return x
    Path(path).write_text(json.dumps(clean(value),indent=2)+'\n')


def stats(values):
    x=np.asarray(values);x=x[np.isfinite(x)]
    return dict(count=len(x),median=float(np.median(x)),p95=float(np.quantile(x,.95))) if len(x) else dict(count=0)
