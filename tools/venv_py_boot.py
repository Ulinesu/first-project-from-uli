"""Run a Python module/script/-c snippet with the repo .venv site-packages.

Usage (invoked with base python -S so base site-packages never leaks in):
  python.exe -S venv_py_boot.py -m pytest tests/test_core.py -v ...
  python.exe -S venv_py_boot.py some_script.py arg1
  python.exe -S venv_py_boot.py -c "import torch; print(torch.__version__)"
"""
import os
import runpy
import site
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV = os.path.join(ROOT, ".venv")
SP = os.path.join(VENV, "Lib", "site-packages")

for key in ("PYTHONPATH", "PYTHONPYCACHEPREFIX", "PYTHONUSERBASE"):
    os.environ.pop(key, None)

sys.prefix = VENV
sys.exec_prefix = VENV
base_sp = os.path.join(sys.base_prefix, "Lib", "site-packages").lower()
# Keep stdlib / DLL paths from base python, drop base site-packages, put venv SP first.
sys.path = [SP] + [p for p in sys.path if p and os.path.abspath(p).lower() != base_sp]
site.addsitedir(SP)
if SP in sys.path:
    sys.path.remove(SP)
sys.path.insert(0, SP)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.executable = os.path.join(VENV, "Scripts", "python.exe")

os.chdir(ROOT)

args = sys.argv[1:]
if not args:
    raise SystemExit("usage: venv_py_boot.py (-m mod | script.py | -c code) [args...]")

if args[0] == "-m":
    mod = args[1]
    sys.argv = [mod] + args[2:]
    runpy.run_module(mod, run_name="__main__", alter_sys=True)
elif args[0] == "-c":
    code = args[1]
    sys.argv = ["-c"] + args[2:]
    g = {"__name__": "__main__", "__file__": "<string>", "__builtins__": __builtins__}
    exec(compile(code, "<string>", "exec"), g, g)
else:
    script = args[0]
    sys.argv = [script] + args[1:]
    runpy.run_path(os.path.abspath(script), run_name="__main__")
