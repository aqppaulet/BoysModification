"""Port only removed warp intrinsics; preserve licensed upstream snapshots."""
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]

def prepare_headers(target):
    upstream = ROOT / 'third_party/gpumultisplit'
    shutil.copytree(upstream / 'src', target)
    replacements = {}
    for path in sorted(target.rglob('*.cuh')):
        text = path.read_text()
        counts = {}
        for old, new in [('__ballot', '__ballot_sync'), ('__shfl', '__shfl_sync'),
                         ('__shfl_up', '__shfl_up_sync'), ('__shfl_down', '__shfl_down_sync'),
                         ('__shfl_xor', '__shfl_xor_sync'), ('__any', '__any_sync'), ('__all', '__all_sync')]:
            text, n = re.subn(r'\b' + old + r'\s*\(', new + '(__activemask(), ', text)
            if n: counts[old] = n
        path.write_text(text)
        if counts: replacements[str(path.relative_to(target))] = counts
    (target / 'PORT_RECEIPT.json').write_text(json.dumps({
        'upstream_commit': 'cd529b6495cdb91237a27acba0e876aec409c6a1',
        'change': 'removed legacy warp intrinsics -> synchronized equivalents using the active mask',
        'replacements': replacements,
        'files_sha256': {str(p.relative_to(target)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in target.rglob('*') if p.is_file()}
    }, indent=2)+'\n')

