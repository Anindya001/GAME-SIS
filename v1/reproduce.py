"""Re-run the decision analysis from the included physical and engineering inputs."""
import sys
import subprocess
import os
from pathlib import Path
base=Path(__file__).resolve().parent
if __name__=='__main__':
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    steps=['game','transitions','assess','boundaries','verify','check_theorem','diagnostic','switches','checks9','candidates','validate9','study10','interval11','review12','validate12']
    if '--figures' in sys.argv:steps.append('figures')
    for stage in steps:
        print('Running',stage,flush=True)
        subprocess.run([sys.executable,str(base/(stage+'.py'))],cwd=base,env=env,check=True)
    print('Decision rerun and checks complete.')
