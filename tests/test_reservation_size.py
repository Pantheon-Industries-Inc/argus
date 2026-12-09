"""The size of the default model's final reservation (label/harness.py final_cost_bound), pinned to its formula.

The spend cap holds this amount before each request is sent, so a bound that grows defers or refuses work a run could
afford, and every billing test that sets a roomy cap (PR 191) passes whatever its size: a bound inflated 1.3x or 1.6x
passed them all. Here the reservation of two fixed requests is worked out by hand from the published rates, and a
bound a micro-dollar off it fails, so 1.1x fails by seven cents or more.

Bound = (prompt bound x input rate x 1.25 + output limit x output rate), rounded up to the micro-dollar, where the
prompt bound is the text's bytes, 1.25 times each image's token estimate (68.8 + 1.115 per 32x32 px patch) and 1,024,
and the 1.25 on the input rate prices every prompt token as a cache write, as OpenRouter bills an uncached one. The
standard rates of gpt-6.2-astra are $8 per million input tokens and $40 per million output tokens; from 272,000 prompt
tokens the long-context rates apply, $16 and $60.
"""
import base64
import io

import pytest
from PIL import Image

from label import harness


def png(w, h):
    buf = io.BytesIO()
    Image.new('RGB', (w, h), (90, 120, 150)).save(buf, format='PNG')
    return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()}}


def test_the_default_model_reserves_its_formula_for_a_standard_prompt():
    # 30,000 text bytes and one 512x384 image (16 x 12 patches: 282.88 tokens, 353.6 bound): 31,377.6 prompt tokens at
    # $10/M and 8,000 output tokens at $40/M is $0.313776 + $0.32
    content = [{'type': 'text', 'text': 'x' * 30_000}, png(512, 384)]
    assert harness.DEFAULT_MODEL == 'openai/gpt-6.2-astra'
    assert harness.final_cost_bound(content, 8_000) == pytest.approx(0.633776, abs=1e-6)


def test_the_default_model_reserves_its_formula_for_a_long_prompt():
    # 300,000 text bytes put the bound past 272,000 tokens: 301,024 prompt tokens at $20/M and 8,000 output tokens at
    # $60/M is $6.02048 + $0.48
    content = [{'type': 'text', 'text': 'x' * 300_000}]
    assert harness.final_cost_bound(content, 8_000) == pytest.approx(6.500480, abs=1e-6)
