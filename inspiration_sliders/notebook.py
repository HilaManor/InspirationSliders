"""Live notebook grid and downloads, without importing Gradio or loading models."""

import base64
from contextlib import closing
from io import BytesIO

from PIL import Image

from . import demo as engine

CUTOFF_LABELS = {'4,3': 'Low', '6,5': 'Medium', '4,4': 'High'}


def _grid_html(run, thumbnails):
    """Render small previews; downloads retain the original PNG resolution."""
    for scale, alpha, path in run.completed:
        if (scale, alpha) not in thumbnails:
            with Image.open(path) as original:
                image = original.convert('RGB')
                image.thumbnail((256, 256))
                buffer = BytesIO()
                image.save(buffer, format='PNG')
            thumbnails[scale, alpha] = base64.b64encode(buffer.getvalue()).decode('ascii')
    html = ['<div style="overflow-x:auto"><table style="width:100%;text-align:center;table-layout:fixed">',
            '<thead><tr><th style="width:65px">Cutoff</th>']
    html.extend(f'<th>{alpha:g}</th>' for alpha in run.magnitudes)
    html.append('</tr></thead><tbody>')
    for scale in run.scales:
        html.append(f'<tr><th>{CUTOFF_LABELS[scale]}</th>')
        for alpha in run.magnitudes:
            preview = thumbnails.get((scale, alpha))
            if preview:
                content = f'<img src="data:image/png;base64,{preview}" style="width:100%;height:100%;object-fit:contain">'
            elif run.active_cell == (scale, alpha):
                step, total = run.active_progress
                label = 'Decoding…' if step == total else f'Generating… {step}/{total}'
                content = f'<div>{label}<br><progress value="{step}" max="{total}" style="width:75%"></progress></div>'
            else:
                content = ''
            html.append('<td style="padding:4px"><div style="aspect-ratio:1;border:1px solid #8886;'
                        'border-radius:6px;display:flex;align-items:center;justify-content:center;'
                        f'overflow:hidden">{content}</div></td>')
        html.append('</tr>')
    html.append('</tbody></table></div>')
    return ''.join(html)


def show_progress(run):
    """Update one grid while generating, then offer a ZIP download button."""
    from IPython.display import display
    from google.colab import files
    import ipywidgets as widgets
    from tqdm.auto import tqdm

    print(f'Images and ZIP are saved in: {run.directory}')
    thumbnails = {}
    grid = widgets.HTML(value=_grid_html(run, thumbnails))
    display(grid)
    active = None
    last_error = ''
    with closing(engine.stream_run(run)) as updates, \
            tqdm(total=len(run.cells), desc='Images', unit='image') as images_bar, \
            tqdm(total=1, desc='Preparing', unit='step') as steps_bar:
        for progress in updates:
            completed = progress.completed
            images_bar.update(len(completed) - images_bar.n)
            if progress.active_cell is not None:
                scale, alpha = progress.active_cell
                step, total = progress.active_progress
                if progress.active_cell != active:
                    active = progress.active_cell
                    steps_bar.reset(total=total)
                label = 'Decoding' if step == total else 'Generating'
                steps_bar.set_description(f'{label}: cutoff {CUTOFF_LABELS[scale]}, magnitude {alpha:g}')
                steps_bar.update(step - steps_bar.n)
            elif active is not None:
                steps_bar.set_description('Image saved')
            grid.value = _grid_html(progress, thumbnails)
            if progress.error and progress.error != last_error:
                last_error = progress.error
                steps_bar.set_description('Interrupted')
                tqdm.write(f'Interrupted: {progress.error} — use Continue to retry missing images.')
    if run.completed:
        archive = run.directory / 'results.zip'
        download = widgets.Button(description='Download images as ZIP', icon='download', layout=widgets.Layout(width='auto'))
        download_output = widgets.Output()

        def download_zip(_):
            with download_output:
                files.download(str(archive))

        download.on_click(download_zip)
        display(download, download_output)
