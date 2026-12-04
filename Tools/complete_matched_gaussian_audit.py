"""Wait for authorized capture, then validate and finalize. Never starts training."""
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[1]
plan=root/'Data/MatchedGaussian_20261105_plan'
pre=root/'Data/PretrainingMatchedGaussian_20261105_100k'
down=root/'Data/GuyotonMatchedGaussian_20261105_50perclass'
while not (pre/'dataset_complete.txt').exists():
    count=len(list(pre.glob('*/*.zip')))*1000
    (plan/'run_status.json').write_text(json.dumps(dict(stage='capture',completed_pretraining_captures=count,requested_pretraining=105000,downstream_complete=(down/'dataset_complete.txt').exists()),indent=2))
    print('Pretraining captured and archived:',count,'/105000',flush=True)
    time.sleep(45)
(plan/'run_status.json').write_text(json.dumps(dict(stage='audit',pretraining_captures=105000,downstream_captures=100),indent=2))
with (plan/'audit.log').open('w') as stream:
    subprocess.run([sys.executable,str(root/'Tools/audit_matched_gaussian.py'),str(pre),str(down)],cwd=root,stdout=stream,stderr=subprocess.STDOUT,check=True)
subprocess.run([sys.executable,str(root/'Tools/finalize_matched_gaussian.py')],cwd=root,check=True)
(plan/'run_status.json').write_text(json.dumps(dict(stage='complete',pretraining_captures=105000,downstream_captures=100,model_training_started=False),indent=2))
print('Generation and full validation complete.',flush=True)
