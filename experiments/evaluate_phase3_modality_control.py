"""Matched external LR control for the frozen LN modality candidate."""
import argparse
from pathlib import Path

import evaluate_phase3 as evaluator

NAME = 'plastic_modality_lr'
POLICY = {'plastic_lr': 1, 'plastic_lrs': {'a': 1, 'v': 4}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--phase', required=True)
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()
    assert NAME not in evaluator.VARIANTS
    evaluator.VARIANTS[NAME] = POLICY
    evaluator.evaluate(args.run.resolve(), 'ks50', args.phase, args.seed, NAME)
