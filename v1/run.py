"""Regenerate the decision study from the distributed scenario values."""
import sys,os,subprocess,tarfile,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
os.chdir(here)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
os.environ.setdefault('GAME_SIS_ROOT',str(here.parent))
def run(*args):
    subprocess.run([sys.executable,'-u',*args],check=True)
if __name__=='__main__':
    pack=Path('records.tar.xz')
    if pack.exists():
        assert hashlib.sha256(pack.read_bytes()).hexdigest()=='52c5ed4ef1990f19a2563d2e83a06efd63f7b507f767d257e2a282fe44e4de83'
        with tarfile.open(pack,'r:xz') as f:
            f.extractall(filter='data')
    if not Path('inputs/engineering.npz').exists():run('rebuild.py')
    if '--prepare' in sys.argv:sys.exit()
    run('reproduce.py','--figures')
    run('checks.py')
    run('counts.py')
