import json,os
from pathlib import Path
p=Path(os.environ['TEMP'])/'f2_audit_out'/'paper_numbers'/'check_result.json'
d=json.loads(p.read_text(encoding='utf-8'))
print(type(d), list(d)[:20])
print(json.dumps({k:(v if not isinstance(v,(list,dict)) else type(v).__name__) for k,v in d.items()},indent=1)[:1500])
