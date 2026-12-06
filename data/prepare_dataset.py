"""Prepare dataset PNGs. Requires Pillow and requests.

python prepare_images.py --csv data.csv --output-dir images
python prepare_images.py --csv data.csv --originals-dir originals --output-dir images
Local directories may be repeated. Crop coordinates are EXIF-corrected original pixels.
The Cars/car_5 entry is horizontally flipped after cropping. Resize uses Pillow Lanczos.
Unsplash downloads require UNSPLASH_ACCESS_KEY. Pixabay requires PIXABAY_API_KEY
with original imageURL access; smaller previews are rejected to preserve crop coordinates.
"""
import argparse
import csv
import os
import re
from io import BytesIO
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlparse, parse_qsl, urlencode, urlunparse
from PIL import Image, ImageOps
import requests


def normalize(value):
    return value.strip().lower().replace(' ', '_')


class Metadata(HTMLParser):
    def __init__(self):
        super().__init__()
        self.image = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'meta' and attrs.get('property', attrs.get('name')) == 'og:image':
            self.image = attrs.get('content')


def download(url):
    parsed_url = urlparse(url)
    host = (parsed_url.hostname or '').lower()
    if host in {'unsplash.com', 'www.unsplash.com'} and parsed_url.path.startswith('/photos/'):
        # Photo IDs are 11 characters and may themselves contain '-' or '_'.
        slug = parsed_url.path.rstrip('/').split('/')[-1]
        photo_id = slug[-11:]
        key = os.environ.get('UNSPLASH_ACCESS_KEY')
        if not key:
            raise ValueError('Unsplash requires UNSPLASH_ACCESS_KEY; alternatively use --originals-dir')
        response = requests.get(f'https://api.unsplash.com/photos/{photo_id}',
                                headers={'Authorization': f'Client-ID {key}', 'Accept-Version': 'v1'}, timeout=45)
        if response.status_code != 200:
            raise ValueError(f'Unsplash API returned HTTP {response.status_code} for photo {photo_id}')
        photo = response.json()
        # Record the download using the endpoint supplied by Unsplash.
        tracked = requests.get(photo['links']['download_location'],
                               headers={'Authorization': f'Client-ID {key}'}, timeout=45)
        if tracked.status_code != 200:
            raise ValueError(f'Unsplash download tracking returned HTTP {tracked.status_code}')
        response = requests.get(photo['urls']['raw'], timeout=45)
        response.raise_for_status()
        return Image.open(BytesIO(response.content))
    if host in {'pixabay.com', 'www.pixabay.com'} and '/photos/' in parsed_url.path:
        match = re.search(r'-(\d+)/?$', parsed_url.path)
        if not match:
            raise ValueError('Cannot resolve Pixabay photo ID')
        key = os.environ.get('PIXABAY_API_KEY')
        if not key:
            raise ValueError('Pixabay requires PIXABAY_API_KEY; alternatively use --originals-dir')
        response = requests.get('https://pixabay.com/api/', params={'key': key, 'id': match[1]}, timeout=45)
        # Do not expose the API key through an HTTPError containing the request URL.
        if response.status_code != 200:
            raise ValueError(f'Pixabay API returned HTTP {response.status_code}')
        hits = response.json().get('hits', [])
        photo = next((hit for hit in hits if str(hit.get('id')) == match[1]), None)
        if not photo:
            raise ValueError('Pixabay photo was not returned by the API')
        image_url = photo.get('imageURL')
        if not image_url:
            raise ValueError('Pixabay API did not provide the original imageURL; use --originals-dir. '
                             'Preview sizes cannot safely use original-pixel crop coordinates.')
        response = requests.get(image_url, timeout=45)
        response.raise_for_status()
        return Image.open(BytesIO(response.content))
    if 'pexels.com/photo/' in url:
        match = re.search(r'-(\d+)/?$', urlparse(url).path)
        if not match:
            raise ValueError('Cannot resolve Pexels photo ID')
        photo_id = match[1]
        for extension in ['jpeg', 'png']:
            response = requests.get(f'https://images.pexels.com/photos/{photo_id}/pexels-photo-{photo_id}.{extension}', timeout=45)
            if response.status_code == 200:
                return Image.open(BytesIO(response.content))
        response.raise_for_status()
    response = requests.get(url, timeout=45)
    response.raise_for_status()
    if response.headers.get('Content-Type', '').startswith('image/'):
        return Image.open(BytesIO(response.content))
    metadata = Metadata()
    metadata.feed(response.text)
    if not metadata.image:
        raise ValueError('Page did not expose a primary image')
    parsed = urlparse(metadata.image)
    if parsed.hostname == 'images.unsplash.com':
        parsed = parsed._replace(query=urlencode([(k, v) for k, v in parse_qsl(parsed.query) if k not in {'w', 'h', 'fit', 'crop', 'rect'}]))
    response = requests.get(urlunparse(parsed), timeout=45)
    response.raise_for_status()
    return Image.open(BytesIO(response.content))


def process(csv_path, output, directories):
    index = {}
    for directory in directories:
        for path in Path(directory).rglob('*'):
            if path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.webp', '.tif', '.tiff'}:
                key = normalize(path.stem)
                if key.endswith('_orig'):
                    key = key[:-5]
                index.setdefault(key, set()).add(path.resolve())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = []
    with open(csv_path, encoding='utf-8-sig', newline='') as stream:
        for number, raw in enumerate(csv.DictReader(stream), 2):
            row = {k.lower(): (v or '').strip() for k, v in raw.items() if k}
            name = row.get('name', '')
            if not name:
                continue
            result = dict(row=number, name=name, status='skipped', reason='', output='')
            try:
                category = row.get('category', row.get('sheet', ''))
                subcategory = row.get('subcategory', '')
                parts = [normalize(s) for s in [category, subcategory, name] if s]
                if any(s in {'.', '..'} or '/' in s or '\\' in s for s in parts):
                    raise ValueError('Unsafe output path component')
                destination = output.joinpath(*parts).with_suffix('.png')
                if destination.exists():
                    raise ValueError('Output already exists; preserved')
                if directories:
                    matches = index.get(normalize(name), set())
                    if len(matches) != 1:
                        raise ValueError(f'Expected one local original; found {len(matches)}')
                    image = Image.open(next(iter(matches)))
                else:
                    image = download(row['url'])
                with image:
                    oriented = ImageOps.exif_transpose(image)
                    x, y, h, w = [int(row[k]) for k in ['x', 'y', 'h', 'w']]
                    if min(x, y) < 0 or min(h, w) <= 0 or x+w > oriented.width or y+h > oriented.height:
                        raise ValueError(f'Crop out of bounds for original {oriented.size}')
                    crop = oriented.crop((x, y, x+w, y+h)).convert('RGB')
                    if normalize(category) == 'cars' and normalize(name) == 'car_5':
                        crop = ImageOps.mirror(crop)
                    resized = crop.resize((1024, 1024), Image.Resampling.LANCZOS)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    resized.save(destination)
                result.update(status='success', output=str(destination))
            except Exception as error:
                result['reason'] = str(error)
            report.append(result)
    with (output/'processing_report.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, ['row', 'name', 'status', 'reason', 'output'])
        writer.writeheader()
        writer.writerows(report)
    skipped = [r for r in report if r['status'] == 'skipped']
    print(f'Success: {len(report)-len(skipped)}; skipped: {len(skipped)}')
    for row in skipped:
        print(f"Skipped {row['name']}: {row['reason']}")
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--csv', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--originals-dir', action='append', default=[])
    args = parser.parse_args()
    process(args.csv, args.output_dir, args.originals_dir)
