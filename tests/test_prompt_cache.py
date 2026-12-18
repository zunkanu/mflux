from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten
from PIL import Image

from mflux.models.common.prompt_cache import PromptCache
from mflux.models.common.tokenizer.tokenizer_output import TokenizerOutput
from mflux.models.qwen.model.qwen_text_encoder.qwen_prompt_encoder import QwenPromptEncoder
from mflux.models.qwen21.model.qwen21_text_encoder.qwen21_prompt_encoder import Qwen21PromptEncoder
from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit
from mflux.models.z_image.model.z_image_text_encoder.prompt_encoder import PromptEncoder as ZImagePromptEncoder


class _ModuleWithPromptCache(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(64, 64)
        self.prompt_cache = PromptCache()


class _FakeQwen21Tokenizer:
    def __init__(self) -> None:
        self.tokenizer = lambda text, add_special_tokens=False: {"input_ids": [1, 2]}

    def tokenize(self, prompt: str) -> TokenizerOutput:
        ids = mx.array([[1, 2, 10, 11]], dtype=mx.int32)
        mask = mx.ones((1, 4), dtype=mx.int32)
        return TokenizerOutput(input_ids=ids, attention_mask=mask)


class _FakeQwenTokenizer:
    def tokenize(self, prompt: str) -> TokenizerOutput:
        ids = mx.array([[1, 2, 3]], dtype=mx.int32)
        mask = mx.ones((1, 3), dtype=mx.int32)
        return TokenizerOutput(input_ids=ids, attention_mask=mask)


class _FakeZImageTokenizer:
    max_length = 8

    def tokenize(self, prompt: str) -> TokenizerOutput:
        ids = mx.array([[4, 5, 0, 0]], dtype=mx.int32)
        mask = mx.array([[1, 1, 0, 0]], dtype=mx.int32)
        return TokenizerOutput(input_ids=ids, attention_mask=mask)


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


@pytest.mark.fast
def test_z_image_honors_instance_max_size_and_skips_eval_when_cache_is_none() -> None:
    tok = _FakeZImageTokenizer()

    def fake_encoder(input_ids: mx.array, attention_mask: mx.array | None) -> mx.array:
        return mx.ones((1, input_ids.shape[1], 8), dtype=mx.float32)

    cache: PromptCache[str, mx.array] = PromptCache(max_size=2)
    for key in ("p1", "p2", "p3"):
        ZImagePromptEncoder.encode_prompt(key, tok, fake_encoder, prompt_cache=cache)
    assert list(cache.keys()) == ["p2", "p3"]

    with pytest.raises(RuntimeError, match="memory saver"):
        ZImagePromptEncoder.encode_prompt("p1", tok, None, prompt_cache=cache)

    with patch("mflux.models.common.prompt_cache.prompt_cache.mx.eval", wraps=mx.eval) as spy_eval:
        uncached = ZImagePromptEncoder.encode_prompt("p4", tok, fake_encoder, prompt_cache=None)
    assert uncached.shape == (2, 8)
    spy_eval.assert_not_called()


@pytest.mark.fast
def test_qwen21_prompt_encoder_evaluates_and_guards_released_encoder() -> None:
    cache: PromptCache[str, tuple[mx.array, mx.array]] = PromptCache()
    tok = _FakeQwen21Tokenizer()
    calls = 0

    def fake_encoder(*, input_ids: mx.array, attention_mask: mx.array) -> mx.array:
        nonlocal calls
        calls += 1
        return mx.ones((1, input_ids.shape[1], 8), dtype=mx.float32) * float(calls)

    with patch("mflux.models.common.prompt_cache.prompt_cache.mx.eval", wraps=mx.eval) as spy_eval:
        embeds1, mask1 = Qwen21PromptEncoder.encode_prompt("a red lantern", cache, tok, fake_encoder)
    assert spy_eval.call_count == 1
    assert embeds1.shape == (1, 2, 8)
    assert mask1.shape == (1, 2)

    embeds2, mask2 = Qwen21PromptEncoder.encode_prompt("a red lantern", cache, tok, None)
    assert calls == 1
    assert mx.array_equal(embeds1, embeds2) and mx.array_equal(mask1, mask2)

    with pytest.raises(RuntimeError, match="memory saver"):
        Qwen21PromptEncoder.encode_prompt("a different prompt", cache, tok, None)


@pytest.mark.fast
def test_qwen_prompt_encoder_uses_tuple_key_and_guards_released_encoder() -> None:
    cache = PromptCache()
    tok = _FakeQwenTokenizer()

    def fake_encoder(*, input_ids: mx.array, attention_mask: mx.array) -> tuple[mx.array, mx.array]:
        return mx.ones((1, input_ids.shape[1], 4)), attention_mask

    out1 = QwenPromptEncoder.encode_prompt("cat|NEG|dog", "blur", cache, tok, fake_encoder)
    assert ("cat|NEG|dog", "blur") in cache

    out2 = QwenPromptEncoder.encode_prompt("cat|NEG|dog", "blur", cache, tok, None)
    assert all(mx.array_equal(a, b) for a, b in zip(out1, out2, strict=True))

    with pytest.raises(RuntimeError, match="memory saver"):
        QwenPromptEncoder.encode_prompt("cat|NEG|dog", "other neg", cache, tok, None)


@pytest.mark.fast
def test_qwen21_edit_caches_text_only_prompts_and_bypasses_cache_with_images() -> None:
    calls = 0

    class _FakeSmallEncoder:
        def encode(self, prompt: str, images: list[Image.Image], processor) -> tuple[mx.array, mx.array]:
            nonlocal calls
            calls += 1
            return mx.ones((1, 3, 4)), mx.ones((1, 3), dtype=mx.int32)

    model = SimpleNamespace(
        small_text_encoder=True,
        text_encoder=_FakeSmallEncoder(),
        processor=object(),
        prompt_cache=PromptCache(),
    )

    QwenImage21Edit._encode_prompt(model, "make it blue", [])
    QwenImage21Edit._encode_prompt(model, "make it blue", [])
    assert calls == 1
    assert "make it blue" in model.prompt_cache

    img = Image.new("RGB", (32, 32))
    QwenImage21Edit._encode_prompt(model, "make it blue", [img])
    QwenImage21Edit._encode_prompt(model, "make it blue", [img])
    assert calls == 3
