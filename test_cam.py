"""
Root launcher for test_cam.py -> scripts/test_cam.py
"""
import os
import sys

SCRIPT_PATH = os.path.join(os.path.dirname(__file__), 'scripts', 'test_cam.py')
if __name__ == '__main__':
    with open(SCRIPT_PATH, 'rb') as f:
        code = compile(f.read(), SCRIPT_PATH, 'exec')
        exec(code, {'__name__': '__main__'})
