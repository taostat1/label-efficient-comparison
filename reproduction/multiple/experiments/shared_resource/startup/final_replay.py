"""Run all dependent comparisons for one pool with the manuscript's elimination margin g."""
import argparse
from check_starts import population_starts,fixed_starts
from dose import fixed,pop

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("plan",choices=["matched","long","pop"])
    a.add_argument("pools",nargs="+",type=int)
    o=a.parse_args()
    for p in o.pools:
        if o.plan=="pop":
            population_starts(p)
            pop(p)
            pop(p,True)
        else:
            fixed_starts(o.plan,p)
            fixed(o.plan,p)
            fixed(o.plan,p,True)
