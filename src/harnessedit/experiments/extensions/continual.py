"""One continuous Warm-Online benchmark sequence for each Generator."""
from contextlib import nullcontext

from harnessedit.experiments.extensions.common import timing_reference
from harnessedit.experiments.extensions.progress import task_key
from harnessedit.serving.studies import running


def continual(study, pools, settings):
    cfg, progress = study.config, getattr(study, 'progress', None)
    for generator in cfg['generators']:
        snapshot, kind = study.bindings[generator]['path'], 'train'
        if progress:
            progress.phase(f'{generator}: Loading models')
        with running(generator, study.root, cfg['services']):
            if progress:
                progress.phase(f'{generator}: Preparing routing timing priors')
            reference = timing_reference(study.root, generator, cfg, progress=progress)
            for stage, benchmark in enumerate(cfg['continual']['sequence'], 1):
                metadata = {'part': 'continual', 'protocol': 'single-stream-warm-online', 'stage': stage}
                context = progress.task(task_key(generator, benchmark, 'continual-online', stage)) if progress else nullcontext(None)
                with context as callback:
                    folder = study.job(generator=generator, benchmark=benchmark, samples=pools[benchmark],
                        settings=settings[benchmark], reference=reference, memory=snapshot, memory_kind=kind,
                        label='continual-online', progress=callback, metadata=metadata)
                    snapshot = str(study.export_memory(folder, generator, metadata, callback))
                    kind = 'deployment'
