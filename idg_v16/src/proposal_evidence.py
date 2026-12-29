import numpy as np
from vision_cache import ious,arr_quant

def evidence(b, scores, i):
    box = b[i]
    ww, hh = box[2:] - box[:2]
    ov = ious(box, b)
    nei = np.flatnonzero((ov >= 0.30) & (np.arange(len(b)) != i))
    nei = nei[np.argsort(-scores[nei], kind="stable")[:48]]
    if len(nei):
        shift = (
            (b[nei] - box)
            * np.array([-1.0, -1.0, 1.0, 1.0])
            / np.array([ww, hh, ww, hh])
        )
        wgt = scores[nei]
        votes = [min(0.35, max(0.0, arr_quant(shift[:, j], wgt))) for j in range(4)]
        desc = [
            len(nei),
            wgt.mean(),
            np.average(ov[nei], weights=wgt),
            np.average(shift.std(1), weights=wgt),
        ]
    else:
        votes = [0.0] * 4
        desc = [0.0] * 4
    return [*votes, *desc]


