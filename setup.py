"""Shim for toolchains too old for PEP 660 editable installs.

All metadata lives in pyproject.toml; setuptools reads it from there. This file
exists only so `pip install -e .` works on pip < 21.3, which some managed
cluster images still ship ("File 'setup.py' not found. Directory cannot be
installed in editable mode").

Note that the harness does not actually require installation: every entry point
in scripts/ and tests/ inserts src/ onto sys.path itself, so installing only
the third-party dependencies is enough to run everything.
"""

from setuptools import setup

setup()
