"""Build a portable dashboard. No AWS credentials or network required."""
from pathlib import Path
import json,sys
p=Path(sys.argv[1] if len(sys.argv)>1 else 'sample/run.json')
d=json.loads(p.read_text())
assert len(d['runs'])==4 and all(len(r['rows']) in (9,12) for r in d['runs'])
report=Path('viewer.html').read_text().replace('DATA_HERE',json.dumps(d).replace('<','\\u003c'))
Path('report.html').write_text(report)
print('Open report.html locally. Source:',p)
