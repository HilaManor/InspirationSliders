"""Stable result identities and small, file-based reuse helpers."""

import hashlib
import json
import re

from PIL import Image

from . import MODEL_ID


def file_digest(path):
    """Hash file contents so replacing an image invalidates its saved results."""
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def generation_identity(pair, seed, threshold=0.5, repetition_ratio=3.0, force_three_passes=False):
    """Record inputs and fixed generation settings, independently of sweep selection."""
    return dict(
        model=MODEL_ID, dtype='bfloat16',
        threshold=threshold, repetition_ratio=repetition_ratio,
        passes=3 if force_three_passes or pair.src_prompt != pair.insp_prompt else 2,
        seed=seed, src_im=str(pair.src_im.absolute()), insp_im=str(pair.insp_im.absolute()),
        src_sha256=file_digest(pair.src_im), insp_sha256=file_digest(pair.insp_im),
        src_prompt=pair.src_prompt, insp_prompt=pair.insp_prompt,
        src_tar_txt=pair.src_tar_txt, insp_tar_txt=pair.insp_tar_txt,
    )


def identity_digest(identity):
    """Serialize identity consistently for naming and content-based lookup."""
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def pair_directory(output, pair, identity):
    """Name a run by its images, seed, and generation identity, without YAML indices."""
    label = re.sub(r'[^\w.-]+', '_', f'{pair.src_im.stem}_to_{pair.insp_im.stem}')[:100]
    return output / label / f'seed_{identity["seed"]}_{identity_digest(identity)[:16]}'


def find_directories(output, pairs, seed, threshold=0.5, repetition_ratio=3.0, force_three_passes=False):
    """Reuse only the directory matching the current input paths and settings."""
    directories, identities = [], []
    for pair in pairs:
        identity = generation_identity(pair, seed, threshold, repetition_ratio, force_three_passes)
        directory = pair_directory(output, pair, identity)
        metadata = directory / 'metadata.json'
        if metadata.exists() and json.loads(metadata.read_text()) != identity:
            raise ValueError(f'Conflicting result identity: {metadata}')
        if directory.exists() and not metadata.exists():
            raise ValueError(f'Cannot reuse a result directory without metadata: {directory}')
        directories.append(directory)
        identities.append(identity)
    return directories, identities


def result_path(directory, scale, alpha):
    """Normalize equivalent magnitudes without rounding distinct float values."""
    value = '0' if alpha == 0 else repr(float(alpha))
    if value.endswith('.0'):
        value = value[:-2]
    return directory / scale.replace(',', '_') / f'alpha_{value}.png'


def completed_image(path):
    """Reuse only fully decodable PNGs; a truncated write is not a completed result."""
    if not path.is_file():
        return False
    try:
        with Image.open(path) as image:
            if image.format != 'PNG':
                return False
            image.load()
        return True
    except (OSError, ValueError):
        return False


def save_image(image, path):
    """Save directly; undecodable files will be regenerated on the next run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format='PNG')


def save_metadata(directory, identity):
    """Write metadata for a new run; existing metadata was checked during lookup."""
    path = directory / 'metadata.json'
    if path.exists():
        return
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(identity, indent=2, sort_keys=True) + '\n')
