#!/usr/bin/env python3
"""Portable validation entrypoint: Python stdlib + Node.js (development only)."""
from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parents[1]
commands=[
    [sys.executable,str(root/'scripts/build_all.py'),'--check'],
    [sys.executable,str(root/'tests/test_offline.py')],
    ['node',str(root/'tests/numerical_invariants.js')],
    *[['node',str(root/'03_regression'/name/'test.js')] for name in ('polynomial','gradient','regularisation')]
]
for command in commands:
    print('>', ' '.join(command),flush=True)
    try:subprocess.run(command,cwd=root,check=True)
    except (subprocess.CalledProcessError,FileNotFoundError) as e:
        print('FAILED:',e,file=sys.stderr)
        sys.exit(1)
print('PASS: all static and numerical checks')
