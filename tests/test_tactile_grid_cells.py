"""A tactile pad's image takes a smaller grid cell and stays out of the first and last detail views
(label/episode.py TACTILE_CELL_SHARE). On yxma/React-lerobot the two GelSight rows were 40% of every grid's tokens, and
the detail views repeated both gels at full size, while every gel frame at those instants is already in the grids."""
import base64
import io
import json

import av
import numpy as np
from PIL import Image

from label import episode as me
from tests.test_tactile_capture_selection import recording


def flat_mp4(path, n, w, h, fps):
    with av.open(str(path), 'w') as container:
        stream = container.add_stream('libx264', rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, 'yuv420p'
        for k in range(n):
            frame = av.VideoFrame.from_ndarray(np.full((h, w, 3), 40 + k, np.uint8), format='rgb24')
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def sent_images(request):
    out, caption = [], ''
    for part in request['content']:
        if part['type'] == 'text':
            caption = part['text']
        else:
            raw = base64.b64decode(part['image_url']['url'].split(',', 1)[1])
            out.append((caption, Image.open(io.BytesIO(raw))))
    return out


def test_tactile_pad_gets_a_smaller_grid_cell_and_no_detail_view(tmp_path):
    folder = recording(tmp_path)   # a 240x160 gel camera named gelsight, 91 frames at 30fps
    scene = folder / 'scene.mp4'
    flat_mp4(scene, 91, 448, 336, 30)
    ctx = {'episode_id': 'episode_pad', 'profile': 'teleop_arms', 'state_kind': 'none', 'fps': 30,
           'cameras': {'exo': {'name': 'scene', 'width': 448, 'height': 336},
                       'extra1': {'name': 'gelsight', 'width': 240, 'height': 160}}}
    (folder / 'context.json').write_text(json.dumps(ctx))
    (folder / 'sources.json').write_text(json.dumps({
        'exo': {'packed': str(scene), 'base_s': 0., 'n_frames': 91},
        'extra1': {'packed': str(folder / 'tactile.mp4'), 'base_s': 0., 'n_frames': 91}}))
    request = me.build_request(folder, cell_w=224)
    images = sent_images(request)
    grids = [im for caption, im in images if caption.startswith('=== grid') and 'rows scene, gelsight' in caption]
    details = [(caption, im) for caption, im in images if caption.startswith('=== detail view')]
    # the scene's cell is 224x168 and the gel's 112x76 (it was 224x150), each row with its 4px gap under the header
    assert grids and all(im.height == me.GRID_HEADER + (168 + 4) + (76 + 4) for im in grids)
    # both detail views show the scene camera alone, at its native 448x336 under its 26px label
    assert [caption.split('|')[1].strip() for caption, _ in details] == ['camera scene ==='] * 2
    assert all(im.size == (448, 336 + 26) for _, im in details)
    prompt = ''.join(p['text'] for p in request['content'] if p['type'] == 'text')
    assert 'gelsight 112x76 (a tactile pad, at a smaller cell)' in prompt
    assert 'The tactile pads (gelsight) are left out of those larger views' in prompt
