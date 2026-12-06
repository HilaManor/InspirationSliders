"""Session-local, resumable inference shared by the notebook and Gradio app."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import tempfile
import threading
import zipfile

from PIL import Image, ImageOps

from inference import CUTOFF_SCALES, ImagePair, cutoff_scale, magnitude, repetition_ratio
from .results import completed_image, find_directories, generation_identity, result_path, save_image, save_metadata
from .tokens import target_token_indices

_PIPE = None
_LOCK = threading.Lock()
_GPU_IMAGE = None
_PLACEMENT = None
GRID_SCALES = ('4,3', '6,5', '4,4')


def initialize(device='cuda', offload=False, zerogpu=False):
    """Reuse the loaded model and apply changes to its device or CPU offloading."""
    global _PIPE, _GPU_IMAGE, _PLACEMENT
    if zerogpu:
        import spaces
    from .pipeline import load_pipeline
    import torch
    target = torch.device(device)
    if offload not in (False, True, 'disk'):
        raise ValueError('Offload must be False, True, or "disk".')
    if zerogpu and offload == 'disk':
        raise ValueError('Disk offloading is for local/Colab inference, not ZeroGPU.')
    if offload and target.type != 'cuda':
        raise ValueError('CPU offloading requires a CUDA execution device.')
    placement = (str(target), offload)
    with _LOCK:
        if _PIPE is not None and placement != _PLACEMENT and ('disk' in (offload, _PLACEMENT[1])):
            import gc
            _PIPE = None
            gc.collect()
            torch.cuda.empty_cache()
        if _PIPE is None:
            _PIPE = load_pipeline(device=device, offload=offload)
            _PIPE.set_progress_bar_config(disable=True)
        elif placement != _PLACEMENT:
            _PIPE.remove_all_hooks()
            if offload:
                _PIPE.enable_model_cpu_offload(gpu_id=target.index or 0, device='cuda')
            else:
                _PIPE.to(target)
        _PLACEMENT = placement
    if zerogpu and _GPU_IMAGE is None:
        import os
        _GPU_IMAGE = spaces.GPU(duration=int(os.environ.get('DEMO_GPU_SECONDS', '60')))(_generate_image)


def _generate_image(pair, tokens, scale, alpha, seed, threshold, ratio, force_three_passes):
    from .pipeline import generate_stream
    with _LOCK:
        with Image.open(pair.src_im) as src, Image.open(pair.insp_im) as insp:
            steps, start = CUTOFF_SCALES[scale]
            yield from generate_stream(
                _PIPE, src.convert('RGB'), insp.convert('RGB'), pair.src_prompt, pair.insp_prompt,
                *tokens, steps, start, alpha, seed, threshold=threshold,
                repetition_ratio=ratio, force_three_passes=force_three_passes,
            )


@dataclass
class DemoRun:
    """Fixed inference settings with adjustable grid and completion state."""

    pair: ImagePair
    scales: list
    magnitudes: list
    seed: int
    threshold: float
    ratio: float
    force_three_passes: bool
    directory: Path
    identity: dict
    tokens: tuple
    stopped: threading.Event = field(default_factory=threading.Event)
    error: str = ''
    active_cell: tuple | None = None
    active_progress: tuple = (0, 0)
    flat_outputs: bool = False

    @property
    def cells(self):
        cells = []
        for scale in self.scales:
            for alpha in self.magnitudes:
                path = result_path(self.directory, scale, alpha)
                filename = f'seed_{self.seed}_cutoff_{scale.replace(",", "_")}_{path.name}'
                cells.append((scale, alpha, self.directory / filename if self.flat_outputs else path.with_name(filename)))
        return cells

    @property
    def completed(self):
        return [(scale, alpha, path) for scale, alpha, path in self.cells if completed_image(path)]

    def stop(self):
        """Let the current image finish, then stop before the next one."""
        self.stopped.set()

    def archive(self):
        """Package completed PNGs and reproducible settings, including partial runs."""
        path = self.directory / 'results.zip'
        settings = dict(self.identity, cutoff_scales=self.scales, magnitudes=self.magnitudes,
                        complete=len(self.completed) == len(self.cells))
        with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('settings.json', json.dumps(settings, indent=2))
            for _, _, image in self.completed:
                archive.write(image, image.relative_to(self.directory))
        return path


def grid_values(scales, magnitudes):
    """Validate grid values and sort cutoff rows and magnitude columns."""
    selected = {cutoff_scale(value) for value in scales}
    scales = [scale for scale in GRID_SCALES if scale in selected]
    values = magnitudes.replace(',', ' ').split() if isinstance(magnitudes, str) else magnitudes
    alphas = sorted({magnitude(value) for value in values})
    if not scales or not alphas:
        raise ValueError('Select at least one cutoff scale and magnitude.')
    return scales, alphas


def new_run(src, insp, src_prompt, insp_prompt, src_target, insp_target, same_prompt=True,
            scales=('4,4',), magnitudes='1.0', seed=None, threshold=0.5, ratio=3.0, force_three_passes=False,
            output_root=None):
    """Validate a request and freeze uploaded images and effective settings."""
    if _PIPE is None:
        raise RuntimeError('Initialize the demo model before running inference.')
    if src is None or insp is None:
        raise ValueError('Upload both source and inspiration images.')
    scales, alphas = grid_values(scales, magnitudes)
    threshold, ratio = magnitude(threshold), repetition_ratio(ratio)
    if seed is None or (isinstance(seed, str) and not seed.strip()):
        seed = random.getrandbits(32)
    else:
        seed = int(str(seed).strip())
        if not 0 <= seed < 2**64:
            raise ValueError('Seed must be an integer between 0 and 2**64 - 1.')
    if same_prompt:
        insp_prompt, insp_target = src_prompt, src_target
    else:
        insp_prompt = insp_prompt or src_prompt
        src_target = src_target or insp_target
    for label, value in [('Source prompt', src_prompt), ('Inspiration prompt', insp_prompt),
                         ('Source target', src_target), ('Inspiration target', insp_target)]:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{label} must be nonempty.')
    tokens = (target_token_indices(_PIPE.tokenizer, src_prompt, src_target),
              target_token_indices(_PIPE.tokenizer, insp_prompt, insp_target))
    images = []
    for value in (src, insp):
        if isinstance(value, Image.Image):
            image = ImageOps.exif_transpose(value).convert('RGB')
        else:
            with Image.open(value) as original:
                image = ImageOps.exif_transpose(original).convert('RGB')
        _PIPE.image_processor.check_image_input(image)
        images.append(image)
    if output_root is not None:
        root = Path(output_root) / f'run_{seed}'
        suffix = 2
        while root.exists():
            root = Path(output_root) / f'run_{seed}_{suffix}'
            suffix += 1
        root.mkdir(parents=True)
        inputs = root / 'inputs'
        inputs.mkdir()
    else:
        root = Path(tempfile.mkdtemp(prefix='inspiration-sliders-'))
        inputs = root
    for name, image in zip(('source.png', 'inspiration.png'), images):
        image.save(inputs / name)
    pair = ImagePair(inputs / 'source.png', inputs / 'inspiration.png', src_prompt, insp_prompt, src_target, insp_target)
    if output_root is not None:
        directory = root
        identity = generation_identity(pair, seed, threshold, ratio, force_three_passes)
    else:
        directories, identities = find_directories(root / 'outputs', [pair], seed, threshold, ratio, force_three_passes)
        directory, identity = directories[0], identities[0]
    save_metadata(directory, identity)
    return DemoRun(pair, scales, alphas, seed, threshold, ratio, force_three_passes,
                   directory, identity, tokens, flat_outputs=output_root is not None)


def stream_run(run, save_archive=True):
    """Yield before and after each image so the UI can mark the active cell."""
    run.stopped.clear()
    run.error = ''
    run.active_cell = None
    yield run
    try:
        for scale, alpha, path in run.cells:
            if run.stopped.is_set():
                break
            if completed_image(path):
                continue
            run.active_cell = (scale, alpha)
            run.active_progress = (0, CUTOFF_SCALES[scale][0])
            yield run
            for update in (_GPU_IMAGE or _generate_image)(
                run.pair, run.tokens, scale, alpha, run.seed, run.threshold, run.ratio, run.force_three_passes,
            ):
                if isinstance(update, tuple):
                    run.active_progress = update
                    yield run
                else:
                    save_image(update, path)
            run.active_cell = None
            yield run
    except Exception as error:
        run.active_cell = None
        run.error = str(error)
        yield run
    finally:
        run.active_cell = None
        if save_archive:
            run.archive()
    yield run
