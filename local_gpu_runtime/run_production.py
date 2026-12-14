"""Windows entry using native CPython and the project's installed dependencies."""
import runpy
import site
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
site.addsitedir(str(root / '.venv' / 'Lib' / 'site-packages'))
runpy.run_module('local_gpu_runtime.production', run_name='__main__')
