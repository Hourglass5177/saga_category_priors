"""Start the serial controller detached; pass sudo authentication in memory only."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from .common import OUTPUT


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan',type=Path,required=True)
    args=parser.parse_args()
    credential=sys.stdin.buffer.readline()
    if not credential.strip():
        raise ValueError('Authentication input is required')
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/'controller.log').open('ab',buffering=0) as log:
        child=subprocess.Popen([sys.executable,'-m','experiments.category_relations.controller',
            '--plan',str(args.plan),'--sudo-password-stdin'],stdin=subprocess.PIPE,
            stdout=log,stderr=log,start_new_session=True,cwd=Path(__file__).resolve().parents[2])
        child.stdin.write(credential)
        child.stdin.close()
    print(json.dumps(dict(controller_pid=child.pid,log=str(OUTPUT/'controller.log'))),flush=True)


if __name__=='__main__':
    main()
