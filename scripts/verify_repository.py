"""Verify published measurements and numerical archives without changing inputs."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]

def verify():
    items=json.loads((ROOT/'data/catalog.json').read_text())
    archives=json.loads((ROOT/'data/derived/catalog.json').read_text())
    assert len(items)==25
    for item in items+archives:
        p=ROOT/item['path']
        assert p.is_file(),item['path']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],item['path']
    return {'raw_workbooks':len(items),'research_archives':len(archives),'sha256_verified':True}

if __name__=='__main__':print(json.dumps(verify(),indent=2))
