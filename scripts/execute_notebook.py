"""Execute the public notebook in a fresh kernel and save a portable copy."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for name, folder in [('IPYTHONDIR', '.ipython'), ('JUPYTER_CONFIG_DIR', '.jupyter-config'),
                     ('JUPYTER_RUNTIME_DIR', '.jupyter-runtime')]:
    os.environ.setdefault(name, str(ROOT / 'runs' / folder))

import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/executed-study.ipynb')
    args = parser.parse_args()
    notebook = nbformat.read(ROOT / 'notebooks/amazon_recommendation_study.ipynb', as_version=4)
    client = NotebookClient(notebook, timeout=600, kernel_name='python3',
                            resources={'metadata': {'path': str(ROOT)}})
    client.execute()
    # Execution timestamps are machine-specific and add noise to public diffs.
    for cell in notebook.cells:
        cell.metadata.pop('execution', None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, args.output)
    count = sum(cell.cell_type == 'code' for cell in notebook.cells)
    print(f'Executed all {count} code cells without errors.')


if __name__ == '__main__':
    main()
