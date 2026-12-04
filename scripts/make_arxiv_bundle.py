"""Build the arXiv upload bundle from the files the last LaTeX build actually read.

Run `latexmk -pdf main.tex` in paper/ first. The script reads paper/main.fls, copies every input that lives
under paper/ (main.tex, main.bbl, sections, tables and the figures that were included) into paper/arxiv_v1/,
zips it with main.tex at the top level, and then checks that the bundle compiles on its own: it copies the
folder to a temporary directory and runs pdflatex twice without bibtex, as arXiv does with a supplied .bbl.

    python scripts/make_arxiv_bundle.py            # paper/ next to scripts/
    python scripts/make_arxiv_bundle.py --no-check # skip the standalone build
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

SKIP = {'main.aux', 'main.out'}  # build by-products that pdflatex reads back


def inputs_from_fls(paper: Path) -> list[str]:
    root = paper.resolve().as_posix().lower()
    files = set()
    for line in (paper / 'main.fls').read_text(encoding='utf-8', errors='replace').splitlines():
        if not line.startswith('INPUT '):
            continue
        p = line[6:].strip().replace('\\', '/')
        if p.startswith('./'):
            p = paper.resolve().as_posix() + p[1:]
        if not p.lower().startswith(root + '/'):
            continue
        rel = p[len(root) + 1:]
        if rel not in SKIP:
            files.add(rel)
    return sorted(files)


def copy_bundle(paper: Path, files: list[str]) -> Path:
    out = paper / 'arxiv_v1'
    if out.exists():
        shutil.rmtree(out)
    for rel in files:
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(paper / rel, dst)
    return out


def make_zip(out: Path) -> Path:
    zpath = out.with_suffix('.zip')
    zpath.unlink(missing_ok=True)
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file():
                z.write(f, f.relative_to(out).as_posix())
    return zpath


def standalone_check(out: Path) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / 'arxiv'
        shutil.copytree(out, work)
        for _ in range(2):
            subprocess.run(['pdflatex', '-interaction=nonstopmode', 'main.tex'], cwd=work,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log = (work / 'main.log').read_text(encoding='utf-8', errors='replace')
    errors = len(re.findall(r'^!', log, re.M))
    undefined = len(re.findall(r'(Citation|Reference) .* undefined', log))
    pages = re.search(r'Output written on main\.pdf \((\d+) pages', log)
    print(f'standalone build: errors={errors} undefined={undefined} '
          f'pages={pages.group(1) if pages else "none"}')
    return errors == 0 and undefined == 0 and pages is not None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--paper', type=Path, default=Path(__file__).resolve().parent.parent / 'paper')
    ap.add_argument('--no-check', action='store_true', help='skip the standalone pdflatex build')
    args = ap.parse_args()

    if not (args.paper / 'main.fls').exists():
        print('paper/main.fls not found: run latexmk -pdf main.tex in paper/ first', file=sys.stderr)
        return 1
    files = inputs_from_fls(args.paper)
    if 'main.bbl' not in files:
        print('main.bbl was not read by the last build: run bibtex/latexmk first', file=sys.stderr)
        return 1
    out = copy_bundle(args.paper, files)
    zpath = make_zip(out)
    print(f'{len(files)} files -> {out}')
    print(f'{zpath} ({zpath.stat().st_size} bytes)')
    if args.no_check:
        return 0
    return 0 if standalone_check(out) else 1


if __name__ == '__main__':
    sys.exit(main())
