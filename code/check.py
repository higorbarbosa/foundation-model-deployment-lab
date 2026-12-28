"""Offline regression checks for the public FinRoute sample."""
from pathlib import Path
import json
d=json.loads(Path('sample/run.json').read_text())
assert d['api']=='AWS_IAM' and d['invalid']['status']==400
assert [len(r['rows']) for r in d['runs']]==[9,9,9,12]
rows=[x for r in d['runs'] for x in r['rows']]
assert len(d['warm'])==3
for x in rows+d['warm']:
    assert x['status']==200 and x['answer']
    if x['ticket']['kind']=='transaction':
        assert x['route']=='SageMaker CPU' and 'tokensIn' not in x
        assert x['answer']=={'city taxi fare':'transport','fresh grocery market':'groceries','electricity bill':'utilities'}[x['ticket']['text']]
    else:
        assert x['route']=='Bedrock On-Demand' and 0<x['tokensOut']<=64 and x['tokensIn']>0
for name,n in [('Lambda',43),('SageMaker',14)]:
    assert sum(p[1] for p in d['metrics']['AWS/'+name+'/Invocations'])==n
print('39 benchmark calls, 3 warm-ups, 1 rejection. Route and metric checks passed.')
