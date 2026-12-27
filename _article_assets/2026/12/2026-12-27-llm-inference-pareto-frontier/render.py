#!/usr/bin/env python3
"""Rebuild all figures relative to this file; editable code lives in source/."""
from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
runpy.run_path(str(root / 'source/pareto_frontier_figures.py'), run_name='__main__')
