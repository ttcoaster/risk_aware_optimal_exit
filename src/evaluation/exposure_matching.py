"""Time-only benchmarks. All days are one-based decision steps."""
import hashlib
import random
import math

FAMILIES=('EM1','EM2','EM3')

def schedule(family, day, episode_id='', seed=42):
    if family not in FAMILIES or type(day) is not int or not 1<=day<=61:
        raise ValueError('invalid schedule')
    if day==61: return ()  # hold through horizon
    if family=='EM3':
        key=int.from_bytes(hashlib.sha256(f'EM3:{seed}:{episode_id}'.encode()).digest()[:8],'big')
        day=random.Random(key).randint(max(1,day-5),min(61,day+5))
        return schedule('EM1',day)
    if family=='EM1': return ((day,4),)
    # Colliding milestones collapse to the last action; final sale dominates.
    return tuple(sorted({max(1,math.ceil(day*f/4)):a for f,a in enumerate((1,2,2,4),1)}.items()))

def action_at(events, step):
    # Partial orders are attempted once. Final full sale retries until filled.
    if events and step>=events[-1][0]: return 4
    return dict(events).get(step,0)

def match(target, candidates):
    if not math.isfinite(target) or not 0<=target<=1 or not candidates:
        raise ValueError('invalid exposure target')
    if any(not math.isfinite(v) or not 0<=v<=1 for v in candidates.values()):
        raise ValueError('invalid candidate exposure')
    return min(candidates,key=lambda k:(abs(candidates[k]-target),k))
