"""Study-process audit. The production solver receives labelled learning packets only."""
import json
import os
from pathlib import Path
import runpy
import sys

runpy.run_path(str(Path(__file__).resolve().parents[1]/'unified_acceptance/sitecustomize.py'))
forbidden=tuple(os.path.realpath(p) for p in json.loads(os.getenv('POOLED_CV_FORBIDDEN','[]')))


def isolated(event,args):
    if event=='open' and forbidden and isinstance(args[0],(str,bytes,os.PathLike)):
        path=os.fsdecode(args[0])
        # Resolve only possible match roots to keep ordinary model I/O inexpensive.
        path=os.path.abspath(path)
        if any(path==p or path.startswith(p+os.sep) for p in forbidden):
            raise PermissionError('Outside the assigned development phase: '+os.path.basename(path))


sys.addaudithook(isolated)
