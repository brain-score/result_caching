"""Incompatible coordinate-scheme handling in _XarrayStorage.

In brain-score/vision, ``ActivationsExtractorHelper._from_paths_stored``
accumulates layers into one cache entry with ``combine_fields={'layers': 'layer'}``.
Rank-2 transformer blocks carry ``('channel', 'embedding')`` neuroid coords,
while rank-1 classifiers and rank-3 convs carry ``('channel', 'channel_x', 'channel_y')``.
Merging those with ``xr.merge`` crashes (see brain-score/result_caching#17 and
brain-score/vision#2514).

When a newly computed result has a different coordinate scheme from the primary
entry, store each new combination under a separate deterministic entry instead
of raising or mutating coordinates.
"""
import io
import logging
import os
import types

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import result_caching
from result_caching import NotCachedError, store_xarray, store_xarray_s3


class _FakeNeuroidAssembly(xr.DataArray):
    """Minimal stand-in for brainio's NeuroidAssembly.

    Like brainio's DataAssembly subclasses, ``__init__`` re-derives a MultiIndex
    for ``presentation`` and ``neuroid`` whenever given flat same-dim coords
    (which is what ``_netcdf_load`` passes back).
    """

    __slots__ = ()

    def __init__(self, data, coords=None, dims=None, **kwargs):
        if isinstance(data, xr.DataArray) and coords is None and dims is None:
            dims = list(data.dims)
            coord_dict = {}
            for name, values in data.coords.items():
                level_names = getattr(values.variable, 'level_names', None)
                if name in dims and level_names:
                    for level in level_names:
                        lv = data.coords[level]
                        coord_dict[level] = (lv.dims, lv.values)
                else:
                    coord_dict[name] = (values.dims, values.values)
            data = data.values
            coords = coord_dict
        if isinstance(coords, dict):
            coords = self._build_multiindexes(coords, dims)
        super().__init__(data, coords=coords, dims=dims, **kwargs)

    @staticmethod
    def _build_multiindexes(coords, dims):
        grouped = {dim: {} for dim in (dims or [])}
        standalone = {}
        for name, spec in coords.items():
            if isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], (str, tuple)):
                cdims = (spec[0],) if isinstance(spec[0], str) else spec[0]
                if len(cdims) == 1 and cdims[0] in grouped and name != cdims[0]:
                    grouped[cdims[0]][name] = spec[1]
                    continue
            standalone[name] = spec
        result = dict(standalone)
        for dim, levels in grouped.items():
            if len(levels) > 1:
                result[dim] = pd.MultiIndex.from_arrays(list(levels.values()), names=list(levels.keys()))
            elif len(levels) == 1:
                name, vals = next(iter(levels.items()))
                result[name] = (dim, vals)
        return result


def _coord_names_for_dim(array, dim):
    idx = array.indexes.get(dim)
    if isinstance(idx, pd.MultiIndex):
        return list(idx.names)
    return [name for name, val in array.coords.items() if val.dims == (dim,) and name != dim]


def _layer_assembly(layer, n_stim=2, n_neuroid=3, extra_scheme='auto', base_val=None):
    """Build a single-layer assembly matching brainscore_vision's coord schemes."""
    if extra_scheme == 'auto':
        if layer.startswith('blocks.'):
            extra_scheme = 'transformer'
        elif layer.startswith('conv'):
            extra_scheme = 'conv'
        else:
            extra_scheme = 'classifier'

    if base_val is None:
        base_val = float(sum(ord(c) for c in layer))
    values = (np.arange(n_stim * n_neuroid, dtype='float32').reshape(n_stim, n_neuroid) + base_val)

    coords = {
        'stimulus_path': ('presentation', [f'/img/{i}.png' for i in range(n_stim)]),
        'stimulus_id': ('presentation', [f's{i}' for i in range(n_stim)]),
        'layer': ('neuroid', [layer] * n_neuroid),
        'neuroid_id': ('neuroid', [f'{layer}.{i}' for i in range(n_neuroid)]),
        'channel': ('neuroid', list(range(n_neuroid))),
    }
    if extra_scheme == 'transformer':
        coords['embedding'] = ('neuroid', [0] * n_neuroid)
    elif extra_scheme == 'classifier':
        coords['channel_x'] = ('neuroid', [np.nan] * n_neuroid)
        coords['channel_y'] = ('neuroid', [np.nan] * n_neuroid)
    elif extra_scheme == 'conv':
        coords['channel_x'] = ('neuroid', list(range(n_neuroid)))
        coords['channel_y'] = ('neuroid', [0] * n_neuroid)
    else:
        raise ValueError(f'Unknown scheme: {extra_scheme}')

    return _FakeNeuroidAssembly(values, coords=coords, dims=['presentation', 'neuroid'])


def _temporal_layer_assembly(layer, n_stim=2, n_time=2, n_neuroid=3):
    values = np.arange(n_stim * n_time * n_neuroid, dtype='float32').reshape(n_stim, n_time, n_neuroid)
    return xr.DataArray(
        values,
        dims=['presentation', 'time_bin', 'neuroid'],
        coords={
            'presentation': ['a', 'b'],
            'time_bin': [0, 1],
            'layer': ('neuroid', [layer] * n_neuroid),
            'neuroid_num': ('neuroid', list(range(n_neuroid))),
        },
    )


def _concat_same_scheme(assemblies):
    if len(assemblies) == 1:
        return assemblies[0]
    merged = xr.merge([a.rename('z') for a in assemblies])['z'].rename(None)
    return type(assemblies[0])(merged)


class FakeS3:
    def __init__(self):
        self.objects = {}
        self.upload_calls = []
        self.download_calls = []

    def upload_file(self, local_path, bucket, key):
        with open(local_path, 'rb') as f:
            self.objects[(bucket, key)] = f.read()
        self.upload_calls.append(key)

    def put_object(self, Bucket, Key, Body):
        self.objects[(Bucket, Key)] = Body
        self.upload_calls.append(Key)

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise KeyError(f'NoSuchKey {Key}')
        return {'Body': io.BytesIO(self.objects[(Bucket, Key)])}

    def download_file(self, bucket, key, local_path):
        if (bucket, key) not in self.objects:
            raise KeyError(f'NoSuchKey {key}')
        with open(local_path, 'wb') as f:
            f.write(self.objects[(bucket, key)])
        self.download_calls.append(key)


def _outcomes(caplog):
    out = []
    for record in caplog.records:
        message = record.getMessage()
        if 'RESULTCACHING outcome=' not in message:
            continue
        rest = message.split('RESULTCACHING outcome=', 1)[1]
        outcome = rest.split()[0]
        detail = rest.split('key=', 1)[0].strip()
        out.append((outcome, detail))
    return out


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv('RESULTCACHING_HOME', str(tmp_path))
    monkeypatch.delenv('RESULTCACHING_DISABLE', raising=False)
    monkeypatch.delenv('RESULTCACHING_CACHEDONLY', raising=False)
    monkeypatch.delenv('RESULTCACHING_FORMAT', raising=False)
    monkeypatch.delenv('RESULTCACHING_S3_BUCKET', raising=False)
    return tmp_path


def _make_extractor(decorator=None):
    calls = []
    dec = decorator or store_xarray(identifier_ignore=['layers'], combine_fields={'layers': 'layer'})

    @dec
    def extract(identifier, layers):
        calls.append(list(layers))
        return _concat_same_scheme([_layer_assembly(layer) for layer in layers])

    return extract, calls


class TestIncompatibleMultiIndexSchemes:
    def test_transformer_block_then_classifier(self, cache_dir):
        """Core brain-score/vision#2514 repro: blocks.6 then head, then hit, then blocks.7."""
        extract, calls = _make_extractor()

        b6 = extract(identifier='vit', layers=['blocks.6'])
        assert _coord_names_for_dim(b6, 'neuroid') == ['layer', 'neuroid_id', 'channel', 'embedding']

        head = extract(identifier='vit', layers=['head'])
        assert _coord_names_for_dim(head, 'neuroid') == ['layer', 'neuroid_id', 'channel', 'channel_x', 'channel_y']
        assert 'embedding' not in head.coords
        np.testing.assert_array_equal(head.values, _layer_assembly('head').values)

        head_hit = extract(identifier='vit', layers=['head'])
        np.testing.assert_array_equal(head_hit.values, head.values)
        assert calls == [['blocks.6'], ['head']], "second head call must hit separate entry"

        b7 = extract(identifier='vit', layers=['blocks.7'])
        assert _coord_names_for_dim(b7, 'neuroid') == ['layer', 'neuroid_id', 'channel', 'embedding']

        both = extract(identifier='vit', layers=['blocks.6', 'blocks.7'])
        assert calls == [['blocks.6'], ['head'], ['blocks.7']], "blocks.7 must accumulate into primary entry"
        assert _coord_names_for_dim(both, 'neuroid') == ['layer', 'neuroid_id', 'channel', 'embedding']
        assert list(dict.fromkeys(both['layer'].values)) == ['blocks.6', 'blocks.7']

    def test_reverse_order_classifier_then_transformer_blocks(self, cache_dir):
        extract, calls = _make_extractor()

        extract(identifier='vit', layers=['head'])
        extract(identifier='vit', layers=['blocks.6'])
        extract(identifier='vit', layers=['blocks.7'])
        both = extract(identifier='vit', layers=['blocks.6', 'blocks.7'])

        assert calls == [['head'], ['blocks.6'], ['blocks.7']], \
            "compatible separate entries must merge cleanly on cache hit"
        assert _coord_names_for_dim(both, 'neuroid') == ['layer', 'neuroid_id', 'channel', 'embedding']
        assert list(dict.fromkeys(both['layer'].values)) == ['blocks.6', 'blocks.7']

    def test_multi_layer_incompatible_batch_splits_per_layer(self, cache_dir):
        extract, calls = _make_extractor()

        extract(identifier='vit', layers=['head'])
        both = extract(identifier='vit', layers=['blocks.6', 'blocks.7'])
        assert list(dict.fromkeys(both['layer'].values)) == ['blocks.6', 'blocks.7']

        b7 = extract(identifier='vit', layers=['blocks.7'])
        assert calls == [['head'], ['blocks.6', 'blocks.7']], \
            "each layer in an incompatible batch must be saved individually"
        np.testing.assert_array_equal(b7.values, _layer_assembly('blocks.7').values)

    def test_compatible_cnn_layers_use_single_file(self, cache_dir):
        extract, calls = _make_extractor()

        extract(identifier='resnet', layers=['conv1'])
        extract(identifier='resnet', layers=['fc'])
        extract(identifier='resnet', layers=['conv1', 'fc'])

        assert calls == [['conv1'], ['fc']]
        files = [p for p in cache_dir.rglob('*.pkl') if p.is_file()]
        assert len(files) == 1, f"expected single primary entry, got {[f.name for f in files]}"

    def test_mixed_incompatible_request_raises_without_corrupting_cache(self, cache_dir):
        extract, calls = _make_extractor()

        extract(identifier='vit', layers=['blocks.6'])
        extract(identifier='vit', layers=['head'])
        with pytest.raises(ValueError, match='incompatible coordinate schemes'):
            extract(identifier='vit', layers=['blocks.6', 'head'])

        # Both entries remain intact and servable.
        b6 = extract(identifier='vit', layers=['blocks.6'])
        head = extract(identifier='vit', layers=['head'])
        assert calls == [['blocks.6'], ['head']]
        np.testing.assert_array_equal(b6.values, _layer_assembly('blocks.6').values)
        np.testing.assert_array_equal(head.values, _layer_assembly('head').values)

    def test_incompatible_level_order_stored_separately(self, cache_dir):
        calls = []

        @store_xarray(identifier_ignore=['layers'], combine_fields={'layers': 'layer'})
        def extract(identifier, layers):
            layer = layers[0]
            calls.append(layer)
            p_idx = pd.MultiIndex.from_arrays([['p0', 'p1'], ['s0', 's1']], names=['stimulus_path', 'stimulus_id'])
            if layer == 'a':
                n_idx = pd.MultiIndex.from_arrays(
                    [['a', 'a'], [0, 1], [0, 0]], names=['layer', 'channel', 'embedding'])
            else:
                n_idx = pd.MultiIndex.from_arrays(
                    [[0, 1], [0, 0], ['b', 'b']], names=['channel', 'embedding', 'layer'])
            return xr.DataArray(
                np.ones((2, 2), dtype='float32'),
                dims=['presentation', 'neuroid'],
                coords={'presentation': p_idx, 'neuroid': n_idx},
            )

        a = extract(identifier='m', layers=['a'])
        b = extract(identifier='m', layers=['b'])
        b_hit = extract(identifier='m', layers=['b'])
        assert list(a.indexes['neuroid'].names) == ['layer', 'channel', 'embedding']
        assert list(b.indexes['neuroid'].names) == ['channel', 'embedding', 'layer']
        assert list(b_hit.indexes['neuroid'].names) == ['channel', 'embedding', 'layer']
        assert calls == ['a', 'b']


class TestIncompatibleDimensions:
    def test_2d_and_3d_stored_separately(self, cache_dir):
        calls = []

        @store_xarray(identifier_ignore=['layers'], combine_fields={'layers': 'layer'})
        def extract(identifier, layers):
            layer = layers[0]
            calls.append(layer)
            if layer == 'temporal':
                return _temporal_layer_assembly(layer)
            return xr.DataArray(
                np.arange(6, dtype='float32').reshape(2, 3),
                dims=['presentation', 'neuroid'],
                coords={
                    'presentation': ['a', 'b'],
                    'layer': ('neuroid', [layer] * 3),
                    'neuroid_num': ('neuroid', [0, 1, 2]),
                },
            )

        first_2d = extract(identifier='m', layers=['static'])
        first_3d = extract(identifier='m', layers=['temporal'])
        second_3d = extract(identifier='m', layers=['temporal'])
        assert first_2d.dims == ('presentation', 'neuroid')
        assert first_3d.dims == ('presentation', 'time_bin', 'neuroid')
        np.testing.assert_array_equal(second_3d.values, first_3d.values)
        assert calls == ['static', 'temporal']


class TestFormatAndBackends:
    def test_netcdf_round_trip_with_multiindex_subclass(self, cache_dir, monkeypatch):
        monkeypatch.setenv('RESULTCACHING_FORMAT', 'netcdf')
        extract, calls = _make_extractor()

        b6 = extract(identifier='vit', layers=['blocks.6'])
        head = extract(identifier='vit', layers=['head'])
        head_hit = extract(identifier='vit', layers=['head'])
        b6_hit = extract(identifier='vit', layers=['blocks.6'])

        assert calls == [['blocks.6'], ['head']]
        assert type(head_hit) is _FakeNeuroidAssembly
        assert type(b6_hit) is _FakeNeuroidAssembly
        assert _coord_names_for_dim(head_hit, 'neuroid') == ['layer', 'neuroid_id', 'channel', 'channel_x', 'channel_y']
        assert _coord_names_for_dim(b6_hit, 'neuroid') == ['layer', 'neuroid_id', 'channel', 'embedding']
        np.testing.assert_array_equal(head_hit.values, head.values)
        np.testing.assert_array_equal(b6_hit.values, b6.values)

        nc_files = sorted(p for p in cache_dir.rglob('*.nc') if p.is_file())
        manifest_files = sorted(p for p in cache_dir.rglob('*.manifest.json') if p.is_file())
        assert len(nc_files) == 2
        assert len(manifest_files) == 2

    def test_s3_backend_and_unavailable_separate_entry(self, cache_dir, monkeypatch):
        monkeypatch.setenv('RESULTCACHING_S3_BUCKET', 'test-bucket')
        monkeypatch.setenv('RESULTCACHING_S3_PREFIX', 'activations')
        monkeypatch.setenv('RESULTCACHING_S3_EPOCH', '1')
        fake = FakeS3()
        monkeypatch.setattr(result_caching, '_s3_client', lambda: fake)

        extract, calls = _make_extractor(
            decorator=store_xarray_s3(identifier_ignore=['layers'], combine_fields={'layers': 'layer'}))

        extract(identifier='vit', layers=['blocks.6'])
        head = extract(identifier='vit', layers=['head'])
        head_hit = extract(identifier='vit', layers=['head'])
        assert calls == [['blocks.6'], ['head']]
        np.testing.assert_array_equal(head_hit.values, head.values)

        nc_keys = [k for k in fake.objects if k[1].endswith('.nc')]
        assert len(nc_keys) == 2

        # Simulate transient ETag unavailability on the separate entry download.
        real_load = result_caching._XarrayStorage._s3_load
        raised_once = {'done': False}

        def flaky_load(self, ident):
            if 'layer=head' in ident and not raised_once['done']:
                raised_once['done'] = True
                raise result_caching._S3EntryUnavailable(ident)
            return real_load(self, ident)

        monkeypatch.setattr(result_caching._XarrayStorage, '_s3_load', flaky_load)
        head_recomputed = extract(identifier='vit', layers=['head'])
        assert raised_once['done'] is True
        assert calls == [['blocks.6'], ['head'], ['head']]
        np.testing.assert_array_equal(head_recomputed.values, head.values)


class TestEnvFlagsAndLogging:
    def test_cachedonly_hits_primary_and_separate_and_raises_for_missing(self, cache_dir, monkeypatch):
        extract, calls = _make_extractor()
        extract(identifier='vit', layers=['blocks.6'])
        extract(identifier='vit', layers=['head'])

        monkeypatch.setenv('RESULTCACHING_CACHEDONLY', '1')
        extract(identifier='vit', layers=['blocks.6'])
        extract(identifier='vit', layers=['head'])
        assert calls == [['blocks.6'], ['head']]

        with pytest.raises(NotCachedError):
            extract(identifier='vit', layers=['blocks.7'])

    def test_disable_bypasses_primary_and_separate(self, cache_dir, monkeypatch):
        extract, calls = _make_extractor()
        extract(identifier='vit', layers=['blocks.6'])
        extract(identifier='vit', layers=['head'])

        monkeypatch.setenv('RESULTCACHING_DISABLE', '1')
        extract(identifier='vit', layers=['blocks.6'])
        extract(identifier='vit', layers=['head'])
        assert calls == [['blocks.6'], ['head'], ['blocks.6'], ['head']]

    def test_one_outcome_line_per_call(self, cache_dir, caplog):
        extract, _ = _make_extractor()
        with caplog.at_level(logging.INFO):
            extract(identifier='vit', layers=['blocks.6'])
            extract(identifier='vit', layers=['head'])
            extract(identifier='vit', layers=['head'])
            extract(identifier='vit', layers=['blocks.7'])
        assert [o for o, _ in _outcomes(caplog)] == ['miss', 'partial', 'hit', 'partial']


class TestSubFields:
    def test_sub_fields_incompatible_schemes_stored_separately(self, cache_dir):
        calls = []

        @store_xarray(identifier_ignore=['layers'], combine_fields={'layers': 'layer'}, sub_fields=True)
        def extract(identifier, layers):
            layer = layers[0]
            calls.append(layer)
            ns = types.SimpleNamespace()
            ns.center = _layer_assembly(layer, base_val=1.0)
            ns.ceiling = _layer_assembly(layer, base_val=2.0)
            return ns

        b6 = extract(identifier='vit', layers=['blocks.6'])
        head = extract(identifier='vit', layers=['head'])
        head_hit = extract(identifier='vit', layers=['head'])
        assert calls == [['blocks.6'][0], ['head'][0]]
        assert _coord_names_for_dim(b6.center, 'neuroid') == ['layer', 'neuroid_id', 'channel', 'embedding']
        assert _coord_names_for_dim(head.center, 'neuroid') == ['layer', 'neuroid_id', 'channel', 'channel_x', 'channel_y']
        np.testing.assert_array_equal(head_hit.center.values, head.center.values)
        np.testing.assert_array_equal(head_hit.ceiling.values, head.ceiling.values)
