"""Check published numbers against logs and recorded digests without executable files."""
from pathlib import Path
import sys,os
import formal_audit as audit

def main():
    os.chdir(Path(__file__).resolve().parents[1])
    digests={name:sha for sha,name in (line.split() for line in Path('results/formal.sha256').read_text().splitlines())}
    if digests['formal-v0']!=digests['formal-v90']:raise ValueError('A/A digest mismatch')
    print('Source-only: comparing logs with the archived SHA256 list. No ELF verification.')
    audit.local_digest=lambda path: digests[path.name]
    for prefix,version in [('','v7'),('repeat-','v7'),('','v90')]:
        audit.PREFIX=prefix
        if audit.main([sys.argv[0],version]):raise SystemExit(1)
    print('SOURCE DATA REPLAY PASSED')

if __name__=='__main__':main()
