"""D-032 single-prefix controls; fixed-final primary, validation-best secondary."""
import argparse
from pathlib import Path

import torch

from .common import load_config
from .linear_mrl_run import final_evaluation, train, trial_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--joint-source', type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    torch.set_num_threads(8)
    torch.manual_seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError('run inside a GPU allocation')
    if args.root.exists():
        raise FileExistsError('control output root must be fresh')
    if args.joint_source:
        final_evaluation(cfg, args.joint_source, args.root / 'evaluation_final', args.stage,
                         checkpoint_choice='last', dimensions=[2, 4])
    else:
        if cfg['dimensions'] not in [[2], [4]] or cfg['learning_rates'] != [5e-4] or cfg['temperatures'] != [.2]:
            raise ValueError('expected the prespecified single-prefix control')
        train(trial_config(cfg, 0), args.root / 'trial-0', args.stage,
              config_path=args.config, extra_sources=['src/csrv2_repro/linear_mrl_controls.py'])
        for choice, suffix in [('last', 'final'), ('best', 'best')]:
            final_evaluation(cfg, args.root, args.root / f'evaluation_{suffix}', args.stage,
                             checkpoint_choice=choice)


if __name__ == '__main__':
    main()
