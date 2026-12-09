"""Bounds and measurements that must hold for every input of their kind, not for one example.

An image reservation is an upper bound for every published tokenizer, a frame rate is replaced only by times that
leave the declared grid, a saved unpaid failure is read back with the verdict that was made when it was sent, and a
request's cost bound holds what OpenRouter billed for every receipt request without holding many times it.
"""
import base64
import io
import json
import statistics
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from label import pricing
from label.evidence_access import rejected_selection_proof
from label.pricing import image_token_bound
from prepare.formats import measured_rate


def openai_mini_tokens(width, height):
    # gpt-4o mini high detail: fit 2048, shorter side to 768 (downscale only), 2,833 + 5,667 per 512 px tile
    scale = min(1.0, 2048 / max(width, height))
    width, height = width * scale, height * scale
    scale = min(1.0, 768 / min(width, height))
    width, height = width * scale, height * scale
    return 2833 + 5667 * int(np.ceil(width / 512)) * int(np.ceil(height / 512))


def anthropic_tokens(width, height):
    scale = min(1.0, 1568 / max(width, height))
    return int(np.ceil(width * scale * height * scale / 750))


@pytest.mark.parametrize('width', [16, 128, 370, 512, 513, 640, 768, 1024, 1892, 2048, 4096])
@pytest.mark.parametrize('height', [16, 240, 370, 480, 602, 768, 1080, 2048])
def test_the_image_bound_is_at_least_every_published_tokenizer(width, height):
    bound = image_token_bound(width, height)
    assert bound >= openai_mini_tokens(width, height)
    assert bound >= anthropic_tokens(width, height)
    assert bound >= 258 * int(np.ceil(width / 768)) * int(np.ceil(height / 768))      # Gemini tiles


@pytest.mark.parametrize('declared, present', [(30, [1, 3, 5]), (30, [0, 1, 2, 5, 6, 9]), (25, [0, 2, 4, 6, 8]),
                                               (15, [0, 1, 3, 4, 6, 7])])
def test_frames_missing_from_the_declared_grid_keep_the_declared_rate(declared, present):
    extra = {}
    times = np.asarray(present, dtype=np.float64) / declared
    assert measured_rate(extra, 'front', times, float(declared)) == declared
    assert not extra.get('reader_issues')


@pytest.mark.parametrize('declared, actual', [(15, 30), (60, 24), (30, 25), (10, 29.97)])
def test_times_off_the_declared_grid_replace_the_rate_with_an_issue(declared, actual):
    extra = {}
    times = np.arange(90) / actual
    rate = measured_rate(extra, 'front', times, float(declared))
    assert abs(rate - actual) < .05 * actual
    assert [i['kind'] for i in extra['reader_issues']] == ['declared_rate_wrong']


@pytest.mark.parametrize('status', [None, 400, 401, 402, 403, 404, 429, 500, 502, 503])
def test_every_failure_saved_as_unpaid_is_read_back_as_unpaid(status):
    row = {'state': 'rejected unpaid', 'http_status': status, 'http_attempt': 1, 'verified_unpaid': True,
           'cost_usd': 0.0}
    assert rejected_selection_proof(row)
    assert not rejected_selection_proof({**row, 'verified_unpaid': False})
    assert not rejected_selection_proof({**row, 'cost_usd': .01})


@pytest.mark.parametrize('width', [16, 513, 1892, 2048, 4096, 9000])
@pytest.mark.parametrize('height', [16, 769, 1080, 2048, 9000])
def test_an_image_of_unknown_size_is_bounded_by_the_most_any_image_costs(width, height):
    from label.pricing import LARGEST_CHARGED_SIZE, image_sizes
    assert image_sizes([{'type': 'image_url'}]) == [LARGEST_CHARGED_SIZE]
    assert image_token_bound(*LARGEST_CHARGED_SIZE) >= image_token_bound(width, height)


# OpenRouter's GPT-6.1 Sol endpoints on 2026-12-09, as pricing.quote returns them: the long-context rates apply from
# 272,000 prompt tokens
SOL_QUOTES = {tier: {'model': 'openai/gpt-6.1-sol', 'prompt_token_bound': 1_050_000, 'input_usd_per_token': 2 * low_in,
                     'output_usd_per_token': 1.5 * low_out, 'request_usd': 0., 'image_usd': 0.,
                     'rate_tiers': [[0, low_in, low_out], [272_000, 2 * low_in, 1.5 * low_out]]}
              for tier, low_in, low_out in (('standard', 2.5e-6, 1e-5), ('flex', 1.25e-6, 5e-6))}
RECEIPTS = json.loads((Path(__file__).parent / 'request_receipts.json').read_text())['requests']


def _request(text_bytes, sizes):
    parts = [{'type': 'text', 'text': 'x' * text_bytes}]
    for width, height in sizes:
        buf = io.BytesIO()
        Image.new('L', (width, height)).save(buf, 'PNG')
        url = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
        parts.append({'type': 'image_url', 'image_url': {'url': url}})
    return parts


def test_a_request_bound_holds_what_openrouter_billed_and_stays_near_it():
    """Every receipt request, grouped or single, rebuilt from what it sent and bounded at the tier it was billed at,
    never bounds below the billed prompt or cost. The tile ceiling priced at the long-context rates held a median of
    9 times the billed cost at flex and refused a staging group of seven SO-101 episodes; measured image tokens with
    their margin, at the rate tier the prompt bound reaches, hold about 3 times it."""
    ratios = []
    for r in RECEIPTS:
        quote = SOL_QUOTES[r['tier']]
        content = _request(r['text_bytes'], r['image_sizes'])
        assert pricing.prompt_bound(content, quote) >= r['billed_prompt_tokens'], r
        bound = pricing.cost_bound(content, r['output_limit'], quote)
        assert bound >= r['billed_usd'], r
        ratios.append(bound / r['billed_usd'])
    assert len(ratios) == 40 and statistics.median(ratios) < 4


def test_a_grouped_so101_request_fits_a_label_calls_share_of_a_38_dollar_cap():
    # staging release 3 split a $38.06 cap over 7 label calls; each grouped SO-101 request, held at the standard tier
    # that a flex run with a standard fallback reserves, must fit one call's share or its episodes go one at a time
    grouped = [r for r in RECEIPTS if r['footage'] == 'so101' and r['request'] == 'group']
    assert grouped
    for r in grouped:
        content = _request(r['text_bytes'], r['image_sizes'])
        assert pricing.cost_bound(content, r['output_limit'], SOL_QUOTES['standard']) < 38.06 / 7


def test_a_prompt_is_priced_at_every_rate_tier_its_bound_reaches():
    quote = SOL_QUOTES['standard']
    assert pricing.rates_at(quote, 271_999) == pytest.approx((2.5e-6, 1e-5))
    assert pricing.rates_at(quote, 272_000) == pytest.approx((5e-6, 1.5e-5))
    flat = {k: v for k, v in quote.items() if k != 'rate_tiers'}
    # a quote saved before it listed tiers keeps its dearest rates
    assert pricing.rates_at(flat, 1000) == pytest.approx((5e-6, 1.5e-5))


def test_a_model_never_measured_keeps_the_published_tokenizer_ceiling():
    assert pricing.model_image_tokens('custom/model', 996, 374) == image_token_bound(996, 374)
    assert pricing.model_image_tokens(None, 640, 480) == image_token_bound(640, 480)
    assert 500 < pricing.model_image_tokens('openai/gpt-6.1-sol', 996, 374) < image_token_bound(996, 374) / 10


def test_the_quote_keeps_each_prompt_tier_and_a_time_window_applies_at_every_length(monkeypatch):
    payload = {'data': {'id': 'custom/model', 'endpoints': [
        {'context_length': 400_000, 'pricing': {'prompt': '0.000001', 'completion': '0.000004', 'overrides': [
            {'utc_days': ['monday'], 'utc_start': 100, 'utc_end': 400, 'prompt': '0.000002', 'completion': '0.000003'},
            {'min_prompt_tokens': 128000, 'prompt': '0.000005', 'completion': '0.00001'}]}},
        {'context_length': 200_000, 'pricing': {'prompt': '0.0000015', 'completion': '0.000005',
                                                'input_cache_write': '0.0000018'}}]}}
    monkeypatch.setattr(pricing.urllib.request, 'urlopen', lambda *a, **kw: io.BytesIO(json.dumps(payload).encode()))
    quote = pricing.quote('custom/model', 1)
    assert quote['rate_tiers'] == [[0, 2e-6, 5e-6], [128000, 5e-6, 1e-5]]
    assert quote['input_usd_per_token'] == 5e-6 and quote['output_usd_per_token'] == 1e-5
