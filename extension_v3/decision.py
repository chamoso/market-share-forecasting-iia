"""Budgeted monitoring using observed outcomes; no intervention or profit claims."""
import numpy as np

def weights(score,k):
    score=np.asarray(score)
    if score.ndim!=2 or not np.isfinite(score).all() or not 0<k<=score.shape[1]:raise ValueError('Invalid scores/budget')
    cutoff=np.sort(score,axis=1)[:,-k,None]
    above=score>cutoff;ties=score==cutoff
    return above+(k-above.sum(1))[:,None]*ties/ties.sum(1)[:,None]

def evaluate(target,past,pred,k):
    change=np.abs(target-past)
    oracle=np.sort(change,axis=1)[:,-k:].sum(1)
    capture=(weights(np.abs(pred-past),k)*change).sum(1)
    return dict(capture=capture,oracle=oracle,regret=np.maximum(oracle-capture,0))
