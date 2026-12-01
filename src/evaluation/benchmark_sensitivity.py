from src.policies.benchmarks import BenchmarkConfig, BenchmarkPolicy

def candidates():
    out=[]
    for s in (3,5,10):
        out.append((f'SL{s:02d}','SL','B2',BenchmarkConfig(stop_loss=s/100)))
        out.append((f'TR{s:02d}','TR','B5',BenchmarkConfig(trailing_stop=s/100)))
    for t in (5,10,15):
        out.append((f'TP{t:02d}','TP','B3',BenchmarkConfig(take_profit=t/100)))
        for s in (3,5,10): out.append((f'TPSL_T{t:02d}_S{s:02d}','TPSL','B4',BenchmarkConfig(stop_loss=s/100,take_profit=t/100)))
    return sorted(out)

def select(rows):
    return [min((r for r in rows if r['family']==f),key=lambda r:(-r['ceq'],r['candidate'])) for f in sorted({r['family'] for r in rows})]
