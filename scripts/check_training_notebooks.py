"""Syntax-check notebooks, optionally execute smoke cells locally (no pip magic)."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--execute-smoke', action='store_true')
args = parser.parse_args()
for path in sorted(Path('notebooks').glob('0[23]_*.ipynb')):
    book = json.loads(path.read_text(encoding='utf-8'))
    scope = {'display': print}
    for index, cell in enumerate(book['cells']):
        source = ''.join(cell['source'])
        if cell['cell_type'] != 'code' or source.startswith('%pip'):
            continue
        compiled = compile(source, f'{path}:cell-{index}', 'exec')
        if args.execute_smoke and path.name.startswith('03_'):
            exec(compiled, scope)
    print('Checked:', path)
