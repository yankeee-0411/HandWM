"""Arguments shared by the stage scripts."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from handwm_interaction.config import load_paths, load_sequence  # noqa: E402


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--paths', required=True, help='machine paths YAML (see configs/paths.example.yaml)')
    p.add_argument('--config', required=True, help='sequence YAML')
    p.add_argument('--out', help='output folder of this sequence; default <output_root>/<name>')
    p.add_argument('--overwrite', action='store_true', help='redo the stage even if it already succeeded')
    return p


def load(args):
    paths, seq = load_paths(args.paths), load_sequence(args.config)
    out = Path(args.out).resolve() if args.out else Path(paths.output_root)/seq.name
    return paths, seq, out
