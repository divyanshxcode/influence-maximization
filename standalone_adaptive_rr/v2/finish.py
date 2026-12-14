"""Postprocess whenever all rotations have finished, even if the client disconnects."""
import time, json,sys
from pathlib import Path
root=Path(__file__).parent.resolve()
for i in range(900):
    if 'Traceback (most recent call last)' in (root/'comparison.log').read_text():
        sys.exit('See comparison.log')
    if all((root/'results'/g/f'run-{s}.json').exists() and len(json.loads((root/'results'/g/f'run-{s}.json').read_text()))==11 for g in ['Email-EuAll','MathOverflow','WikiTalk-tail1M','AskUbuntu','YouTube'] for s in range(101,121 if g=='YouTube' else 111)):
        from report import report,GRAPHS
        report(GRAPHS)
        break
    time.sleep(15)
else:
    sys.exit('Benchmark still incomplete')
