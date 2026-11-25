"""Independent Warm-Online lambda conditions, each initialized from its local M0."""
from contextlib import nullcontext

from harnessedit.experiments.extensions.common import timing_reference
from harnessedit.experiments.extensions.progress import task_key
from harnessedit.serving.studies import running


def execute(study, pools, settings):
    cfg, progress = study.config, study.progress
    for generator in cfg['generators']:
        if progress:
            progress.phase(f'{generator}: Loading models')
        with running(generator, study.root, cfg['services']):
            if progress:
                progress.phase(f'{generator}: Preparing routing timing priors')
            reference = timing_reference(study.root, generator, cfg, progress=progress)
            for benchmark, samples in pools.items():
                for mode in cfg.get('controls', []):
                    context = progress.task(task_key(generator, benchmark, mode)) if progress else nullcontext(None)
                    with context as callback:
                        study.job(generator=generator, benchmark=benchmark, samples=samples,
                            settings=settings[benchmark], reference=reference,
                            memory=None if mode == 'direct' else study.bindings[generator]['path'],
                            memory_kind='none' if mode == 'direct' else 'train', mode=mode,
                            label=mode, effective_lambda=cfg['reference_lambda'], progress=callback,
                            metadata={'part': 'tradeoff', 'protocol': cfg.get('protocol'), 'control': mode})
                for weight in cfg['effective_lambdas']:
                    label = f'lambda-{weight:g}'
                    context = progress.task(task_key(generator, benchmark, label)) if progress else nullcontext(None)
                    with context as callback:
                        folder = study.job(generator=generator, benchmark=benchmark, samples=samples,
                            settings=settings[benchmark], reference=reference,
                            memory=study.bindings[generator]['path'], memory_kind='train',
                            label=label, effective_lambda=weight, progress=callback,
                            metadata={'part': 'tradeoff', 'protocol': 'independent-warm-online'})
                        study.export_memory(folder, generator, {'part': 'tradeoff', 'lambda': weight}, callback)
