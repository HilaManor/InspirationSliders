"""Run Inspiration Sliders on image pairs specified in a YAML configuration."""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import random
import re

from PIL import Image, ImageDraw, ImageOps
import yaml

from inspiration_sliders.tokens import target_token_indices
from inspiration_sliders.results import (
    completed_image, find_directories, result_path, save_image, save_metadata,
)

# Paper notation (T, t) = (total timesteps, starting timestep) -> (., index of starting timestep)
CUTOFF_SCALES = {'4,4': (4, 0), '6,5': (6, 1), '4,3': (4, 1)}
DEFAULT_MAGNITUDES = [index / 8 for index in range(1, 9)]


@dataclass(frozen=True)
class ImagePair:
    """One source/reference pair and its subject descriptions."""

    src_im: Path
    insp_im: Path
    src_prompt: str
    insp_prompt: str
    src_tar_txt: str
    insp_tar_txt: str


def cutoff_scale(value):
    """Parse a paper preset, optionally enclosed in parentheses."""
    key = value.strip()
    if key.startswith('(') and key.endswith(')'):
        key = key[1:-1].strip()
    key = re.sub(r'\s+', '', key)
    if key not in CUTOFF_SCALES:
        raise argparse.ArgumentTypeError('Choose (4,4), (6,5), or (4,3).')
    return key


def magnitude(value):
    """Parse a finite interpolation magnitude in [0, 1]."""
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise argparse.ArgumentTypeError('Values must be finite numbers in [0, 1].')
    return number


def repetition_ratio(value):
    """Parse a finite ratio of subject-token repetition weights."""
    number = float(value)
    if not math.isfinite(number) or (number != -1 and number < 1):
        raise argparse.ArgumentTypeError('Repetition ratio must be -1 (disabled) or a finite number at least 1.')
    return number


def parse_pair(entry):
    """Validate one source/inspiration YAML entry without loading model weights."""
    paths = []
    for field in ('src_im', 'insp_im'):
        value = entry.get(field)
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError(f'{field} must specify exactly one image path.')
        path = Path(value)
        if not path.is_file():
            raise ValueError(f'{field}: image does not exist: {path}')
        with Image.open(path) as image:
            image.load()
        paths.append(path)

    prompts = []
    for field in ('src_prompt', 'insp_prompt'):
        value = entry.get(field, entry.get('src_prompt') if field == 'insp_prompt' else None)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{field} must be a nonempty prompt.')
        prompts.append(value)

    insp_tar_txt = entry.get('insp_tar_txt')
    src_tar_txt = entry.get('src_tar_txt', insp_tar_txt)
    for field, value in (('src_tar_txt', src_tar_txt), ('insp_tar_txt', insp_tar_txt)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{field} must be a single nonempty target phrase string.')

    supported = {'src_im', 'insp_im', 'src_prompt', 'insp_prompt', 'insp_tar_txt', 'src_tar_txt'}
    unknown = set(entry) - supported
    if unknown:
        raise ValueError(f'Unsupported pair fields: {", ".join(sorted(unknown))}.')
    return ImagePair(*paths, *prompts, src_tar_txt, insp_tar_txt)


def validate_outputs(args, pairs):
    """Resolve stable output directories and remove repeated sweep settings."""
    args.cutoff_scales = list(dict.fromkeys(args.cutoff_scales))
    args.magnitudes = list(dict.fromkeys(args.magnitudes))
    return find_directories(args.output, pairs, args.seed, args.threshold, args.repetition_ratio,
                            args.force_three_passes)


def save_grid(path, src_im, insp_im, scales, magnitudes, results):
    """Save source/reference thumbnails and a labeled preset-by-magnitude grid."""
    cell, label = 192, 30
    left = 100
    columns = max(2, len(magnitudes))
    grid = Image.new('RGB', (left + columns * cell, (len(scales) + 1) * (cell + label)), 'white')
    draw = ImageDraw.Draw(grid)

    def paste(image, column, row, caption):
        thumb = ImageOps.contain(image.convert('RGB'), (cell, cell))
        x, y = left + column * cell, row * (cell + label)
        draw.text((x + 5, y + 6), caption, fill='black')
        grid.paste(thumb, (x + (cell - thumb.width) // 2, y + label + (cell - thumb.height) // 2))

    paste(src_im, 0, 0, 'Source')
    paste(insp_im, 1, 0, 'Inspiration')
    for row, scale in enumerate(scales, 1):
        draw.text((5, row * (cell + label) + label), f'({scale})', fill='black')
        for column, alpha in enumerate(magnitudes):
            with Image.open(results[scale, alpha]) as image:
                paste(image, column, row, f'alpha={alpha:g}')
    grid.save(path)


def run(args, pairs, directories, identities):
    """Load the model once, validate token spans, and execute the complete sweep."""
    # Resolve every requested image before importing the model dependencies.
    work = {}
    for pair, directory in zip(pairs, directories):
        if directory not in work:
            results = {(scale, alpha): result_path(directory, scale, alpha)
                       for scale in args.cutoff_scales for alpha in args.magnitudes}
            missing = [key for key, path in results.items() if not completed_image(path)]
            work[directory] = (pair, results, missing)
    pending = [(directory, pair) for directory, (pair, _, missing) in work.items() if missing]
    targets = {}
    if pending:
        from inspiration_sliders.pipeline import generate, load_pipeline
        pipe = load_pipeline(device=args.device, offload=args.offload)
        targets = {
            directory: (target_token_indices(pipe.tokenizer, pair.src_prompt, pair.src_tar_txt),
                        target_token_indices(pipe.tokenizer, pair.insp_prompt, pair.insp_tar_txt))
            for directory, pair in pending
        }
    metadata = dict(zip(directories, identities))
    for directory, (pair, results, missing) in work.items():
        save_metadata(directory, metadata[directory])
        with Image.open(pair.src_im) as image:
            src_im = ImageOps.exif_transpose(image).convert('RGB')
        with Image.open(pair.insp_im) as image:
            insp_im = ImageOps.exif_transpose(image).convert('RGB')
        print(f'{directory}: {len(results) - len(missing)} cached, {len(missing)} to generate', flush=True)
        for scale, alpha in missing:
            steps, start_t_idx = CUTOFF_SCALES[scale]
            src_token_indices, insp_token_indices = targets[directory]
            print(f'{directory.parent.name} | ({scale}) | alpha={alpha:g}', flush=True)
            image = generate(
                pipe, src_im, insp_im, pair.src_prompt, pair.insp_prompt, src_token_indices, insp_token_indices,
                steps=steps, start_t_idx=start_t_idx, magnitude=alpha, seed=args.seed,
                threshold=args.threshold, repetition_ratio=args.repetition_ratio,
                force_three_passes=args.force_three_passes,
            )
            save_image(image, results[scale, alpha])
        save_grid(directory / 'grid.png', src_im, insp_im, args.cutoff_scales, args.magnitudes, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='YAML list containing one or more image pairs.')
    parser.add_argument('--cutoff_scales', nargs='+', type=cutoff_scale, default=list(CUTOFF_SCALES),
                        help='Paper presets, e.g. "(4,4)" "(6,5)" "(4,3)"; default: all three.')
    parser.add_argument('--magnitudes', nargs='+', type=magnitude, default=DEFAULT_MAGNITUDES,
                        help='Default: eight values from 0.125 through 1.0.')
    parser.add_argument('--threshold', type=magnitude, default=0.5,
                        help='Subject relevance threshold in [0, 1] (default: 0.5).')
    parser.add_argument('--repetition_ratio', type=repetition_ratio, default=3.0,
                        help='Repetition weight ratio: -1 disables repetition, 1 is uniform, >=1 is weighted (default: 3).')
    parser.add_argument('--output', type=Path, default=Path('outputs'))
    parser.add_argument('--force_three_passes', action='store_true',
                        help='Use three passes even for identical prompts (default: two for identical prompts).')
    parser.add_argument('--seed', type=int, default=None,
                        help='Seed shared by all pairs and grid cells; default: choose a random seed per run.')
    parser.add_argument('--device', default='cuda', help='Execution device, e.g. cuda:0.')
    parser.add_argument('--offload', action='store_true', help='Offload FLUX.2-klein components to CPU between uses.')
    args = parser.parse_args()

    with args.config.open(encoding='utf-8') as handle:
        entries = yaml.safe_load(handle)
    pairs = [parse_pair(entry) for entry in entries]

    if args.seed is None:
        args.seed = random.getrandbits(32)
    print(f'Seed: {args.seed}', flush=True)
    directories, identities = validate_outputs(args, pairs)
    run(args, pairs, directories, identities)


if __name__ == '__main__':
    main()
