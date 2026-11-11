"""Summarize and audit the frozen final batch without restarting simulations."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait',action='store_true',help='Wait for final checkpoints')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    out=root/'results/r2_recomputed'
    manifest=json.loads((out/'final_batch_manifest.json').read_text(encoding='utf-8'))
    expected={
        job['key']:hashlib.sha256(
            (manifest['source_sha256']+json.dumps(job,sort_keys=True)).encode()
        ).hexdigest()
        for job in manifest['jobs']
    }
    last_count=None
    while True:
        completed=[]
        for key,signature in expected.items():
            path=out/'checkpoints'/f'{key}.json'
            if path.exists():
                record=json.loads(path.read_text(encoding='utf-8'))
                if record.get('signature')==signature:
                    completed.append(record)
        if len(completed)!=last_count:
            print(f'Final checkpoints: {len(completed)}/{len(expected)}',flush=True)
            last_count=len(completed)
        if len(completed)==len(expected):
            failed=[r['key'] for r in completed if not r['success']]
            if failed:
                raise RuntimeError(f'Final simulations failed: {failed}')
            break
        if not args.wait:
            raise RuntimeError('Final batch is incomplete; use --wait to monitor it')
        time.sleep(15)
    commands=[
        ('postprocess.log',['scripts/recompute_r2.py','--postprocess-only']),
        ('summary_processing.log',['scripts/summarize_r2.py']),
        ('output_audit.log',['scripts/audit_r2_outputs.py']),
    ]
    for log_name,arguments in commands:
        print('Running:',arguments,flush=True)
        with (out/log_name).open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-X','utf8',*arguments],cwd=root,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    print('Final postprocessing and numerical/serialization audit completed.',flush=True)


if __name__=='__main__':
    main()
