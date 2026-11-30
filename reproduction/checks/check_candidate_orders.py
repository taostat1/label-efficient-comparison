"""Evaluate exact ridge-logistic loss gaps for the two lower-bound families."""
from itertools import product
from math import ceil, exp, log2
from pathlib import Path
import csv

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
LAMBDA = 1/(1+exp(1))  # makes two positive training rows of feature 1 give theta=1
DELTA = .05


def risk(logits, answers):
    return (np.logaddexp(0,logits) - logits*answers).mean(axis=1)


def blocks(k,m,theta):
    count=(k-1)*m
    rows=2*count+1
    ref=np.ones(rows)
    ref[0:-1:2]=-1
    ref[-1]=-1
    z=np.tile(ref,(k,1))
    for j in range(1,k):
        start=(j-1)*2*m
        z[j,start:start+2*m]*=-1
        z[j,-1]=1
    logits=theta*z
    y=np.zeros(rows)
    base=risk(logits,y)
    gap=theta/rows
    g=theta/(4*k*k)
    assert (np.abs(base[1:]-base[0]-gap)<1e-12).all()
    assert g<gap and np.sum(base<=base.min()+g)==1
    for v in range(0,2*count,2):
        y[v]=1
        after=risk(logits,y)
        j=v//(2*m)+1
        assert np.argmin(after)==j and np.sum(after<=after.min()+g)==1
        assert abs(after[0]-after[j]-gap)<1e-12
        y[v]=0
    return dict(family="blocks",K=k,m=m,validation_labels=rows,g=g,exact_margin=gap,
                labels_lower=count*(1-2*DELTA),labels_upper=rows,worlds_verified=1+count)


def walsh(k,theta):
    d=ceil(log2(k))
    features=np.array([[(-1)**((j & x).bit_count()) for x in range(1<<d)]
                       for j in range(k)])
    logits=theta*features
    g=theta/4
    for j,code in enumerate(features):
        scores=risk(logits,(code+1)/2)
        assert np.argmin(scores)==j
        assert np.allclose(np.delete(scores-scores[j],j),theta/2)
        assert np.sum(scores<=scores.min()+g)==1
    h=-DELTA*log2(DELTA)-(1-DELTA)*log2(1-DELTA)
    return dict(family="parity",K=k,m="",validation_labels=1<<d,g=g,exact_margin=theta/2,
                labels_lower=log2(k)-h-DELTA*log2(k-1),labels_upper=1<<d,worlds_verified=k)


def exhaustive_small(theta):
    # Check all labelings of the three validation coordinates for the K=2,m=1 design.
    z=np.array([[-1,1,-1],[1,-1,1]])
    for y1,y2 in product((0,1),repeat=2):
        mean=(y1+y2)/2
        head=brentq(lambda v: 1/(1+exp(-v))-mean+LAMBDA*v,-4,4)
        for answers in product((0,1),repeat=3):
            y=np.array(answers)
            scores=risk(z*head,y)
            assert abs((scores[1]-scores[0])-head*((1-2*y[0])-(1-2*y[1])+(1-2*y[2]))/3)<1e-13
        if y1==y2==1:
            assert abs(head-theta)<1e-13


if __name__=="__main__":
    theta=brentq(lambda x: LAMBDA*x-1/(1+exp(x)),0,2)
    exhaustive_small(theta)
    rows=[]
    for k in (2,3,4,8,16,32):
        rows.extend([walsh(k,theta),blocks(k,1,theta),blocks(k,k,theta)])
    with (HERE/"lower_bound_designs.csv").open("w",encoding="utf8",newline="") as out:
        w=csv.DictWriter(out,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Exact split/population gaps verified on",sum(r["worlds_verified"] for r in rows),
          "indexed candidate/labeling cases and 32 exhaustive small-design worlds.")
