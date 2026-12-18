from unittest.mock import patch

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from mflux.models.common.prompt_cache import PromptCache


class _ModuleWithPromptCache(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(64, 64)
        self.prompt_cache = PromptCache()


@pytest.mark.fast
def test_prompt_cache_enforces_lru_and_non_mutating_mapping_operations() -> None:
    cache: PromptCache[str, int] = PromptCache({"a": 1, "b": 2, "c": 3}, max_size=3)

    # Membership, views, equality, and copy construction must neither raise RuntimeError nor reorder LRU.
    assert "a" in cache
    assert "z" not in cache
    assert list(cache.keys()) == ["a", "b", "c"]
    assert list(cache.items()) == [("a", 1), ("b", 2), ("c", 3)]
    assert list(cache.values()) == [1, 2, 3]
    assert cache == {"a": 1, "b": 2, "c": 3}
    copied = PromptCache(cache)
    assert list(copied.items()) == [("a", 1), ("b", 2), ("c", 3)]
    assert list(cache.keys()) == ["a", "b", "c"]

    # Explicit read promotes "a", so inserting "d" evicts "b".
    assert cache["a"] == 1
    cache["d"] = 4
    assert list(cache.keys()) == ["c", "a", "d"]
    assert dict(cache) == {"c": 3, "a": 1, "d": 4}

    # Evicted key misses cleanly.
    assert "b" not in cache
    with pytest.raises(KeyError):
        _ = cache["b"]

    cache.clear()
    assert cache == {}


@pytest.mark.fast
@pytest.mark.parametrize("bad_size", [0, -1])
def test_prompt_cache_rejects_non_positive_max_size(bad_size: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        PromptCache(max_size=bad_size)
    with pytest.raises(ValueError, match="at least 1"):
        PromptCache.store({}, "a", mx.ones((1,)), dict_max_size=bad_size)


@pytest.mark.fast
def test_prompt_cache_stays_out_of_mlx_parameters_and_quantization() -> None:
    module = _ModuleWithPromptCache()
    module.prompt_cache["single"] = mx.ones((64, 64))
    module.prompt_cache["tuple"] = (mx.ones((64, 64)), mx.zeros((2,)))
    module.prompt_cache["list"] = [mx.ones((64, 64))]
    module.prompt_cache["dict"] = {"tokens": mx.ones((64, 64))}

    nn.quantize(module, group_size=64, bits=4)
    assert isinstance(module.linear, nn.QuantizedLinear)
    assert module.prompt_cache["single"].shape == (64, 64)

    param_keys = [key for key, _ in tree_flatten(module.parameters())]
    trainable_keys = [key for key, _ in tree_flatten(module.trainable_parameters())]
    assert not any(key.startswith("prompt_cache") for key in param_keys)
    assert not any(key.startswith("prompt_cache") for key in trainable_keys)


@pytest.mark.fast
def test_prompt_cache_evaluates_nested_arrays_on_store() -> None:
    a = mx.arange(4, dtype=mx.float32) + 1.0
    b = mx.arange(2, dtype=mx.float32) * 2.0
    cache: PromptCache[str, tuple[mx.array, dict[str, mx.array]]] = PromptCache()

    with patch("mflux.models.common.prompt_cache.prompt_cache.mx.eval", wraps=mx.eval) as spy_eval:
        cache["k"] = (a, {"nested": b})

    spy_eval.assert_called_once()
    evaluated_ids = {id(arg) for arg in spy_eval.call_args.args}
    assert evaluated_ids == {id(a), id(b)}
