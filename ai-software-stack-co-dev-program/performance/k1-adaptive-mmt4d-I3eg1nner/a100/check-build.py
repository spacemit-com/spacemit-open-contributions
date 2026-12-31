from pathlib import Path
__file__=str(Path(__file__).resolve().parents[1]/'scripts/a100-build.py')
s=Path(__file__).read_text().replace(' -Ibuild/src-v72/{',' -Ia100 -Ibuild/src-v72/{').replace('build/a100-check\n','a100/check-c2\n')
assert ' -Ia100 ' in s and 'sha256sum a100/check-c2' in s
exec(s)
