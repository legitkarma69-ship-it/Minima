"""Paired validation comparisons for fixed-configuration training experiments."""
import math
import statistics


def paired_summary(pairs):
    """Conditional on fixed inputs and hyperparameters."""
    deltas=[p["candidate_loss"]-p["control_loss"] for p in pairs]
    if len(deltas)<2 or len(set(p["seed"] for p in pairs))!=len(pairs) or not all(map(math.isfinite,deltas)):
        raise ValueError("Expected distinct complete paired trials")
    wins=sum(d<0 for d in deltas)
    losses=sum(d>0 for d in deltas)
    n=wins+losses
    tail=sum(math.comb(n,k) for k in range(min(wins,losses)+1))
    probability=min(1.0,2*tail/(2**n))
    mean=statistics.mean(deltas)
    decision="inconclusive"
    if probability<=.05 and abs(mean)>.001:
        if wins>losses and mean<0:
            decision="candidate"
        elif losses>wins and mean>0:
            decision="control"
    return dict(pairs=len(pairs),wins=wins,losses=losses,ties=len(deltas)-n,
                mean_delta=mean,median_delta=statistics.median(deltas),stdev=statistics.stdev(deltas),
                two_sided_sign_p=probability,preferred=decision)
