"""Regenerate the article results and build the article and policy supplement."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / 'build'


def run(*command, cwd=ROOT, env, quiet=False):
    subprocess.run(command, cwd=cwd, env=env, check=True,
                   stdout=subprocess.DEVNULL if quiet else None)


def verify_reference_files():
    """Compare the shipped numerical reference files with the current output files."""
    mismatches = []
    lines = (ROOT / 'reference_sha256.txt').read_text().splitlines()
    for line in lines:
        digest, name = line.split(maxsplit=1)
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            mismatches.append(name)
    if mismatches:
        print('Files differing from the archived reference (see README for comparison guidance):')
        print('\n'.join(mismatches))
    print(f'{len(lines)-len(mismatches)}/{len(lines)} reference files are byte-for-byte matches.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-compute', action='store_true',
                        help='compile the PDFs using the numerical files already present')
    args = parser.parse_args()
    BUILD.mkdir(exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    if not args.skip_compute:
        run(sys.executable, 'replicate.py', env=env)
        run(sys.executable, 'publication.py', env=env)
        run(sys.executable, '-m', 'unittest', '-v', env=env)
        run(sys.executable, 'scan.py', cwd=ROOT / 'wide_policy', env=env)
    run(sys.executable, 'build.py', '--skip-compute', cwd=ROOT / 'wide_policy', env=env)
    verify_reference_files()
    env['TEXINPUTS'] = str(ROOT / 'typeset') + os.pathsep + env.get('TEXINPUTS', '')
    command = ('pdflatex', '-no-shell-escape', '-halt-on-error', '-interaction=nonstopmode',
               f'-output-directory={BUILD}', 'typeset/manuscript_complete.tex')
    for _ in range(3):
        run(*command, env=env, quiet=True)
    log = (BUILD / 'manuscript_complete.log').read_text(errors='replace')
    unresolved = set(re.findall(r"(?:Reference|Citation) [\s]*\x60([^']+)'", log))
    if unresolved:
        raise RuntimeError(f'Unresolved manuscript references or citations: {sorted(unresolved)}')
    print(f'Article with technical appendix: {BUILD / "manuscript_complete.pdf"}')
    print(f'10–30-year policy supplement: {ROOT / "wide_policy/patent_term_10_30.pdf"}')


if __name__ == '__main__':
    main()
