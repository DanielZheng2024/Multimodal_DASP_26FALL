"""VGGSound fixed LN transfer and its matched modality-LR control."""
import sys
from pathlib import Path
import evaluate_phase3 as evaluator


if __name__ == '__main__':
    name = sys.argv[2]
    assert name in ('ln4_p3_modality_lr', 'plastic_modality_lr')
    evaluator.VARIANTS['plastic_modality_lr'] = {'plastic_lr': 1, 'plastic_lrs': {'a': 1, 'v': 4}}
    evaluator.evaluate(Path(sys.argv[1]).resolve(), 'vggsound', 'closure_confirm', 1, name)
