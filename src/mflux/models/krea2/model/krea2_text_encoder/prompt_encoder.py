from collections.abc import MutableMapping

import mlx.core as mx

from mflux.models.common.prompt_cache import PromptCache
from mflux.models.common.tokenizer import Tokenizer
from mflux.models.krea2.model.krea2_text_encoder.text_encoder import Krea2TextEncoder


class Krea2PromptEncoder:
    @staticmethod
    def encode_prompt(
        prompt: str,
        tokenizer: Tokenizer,
        text_encoder: Krea2TextEncoder,
    ) -> mx.array:
        tokens = tokenizer.tokenize(prompt)
        return text_encoder.get_prompt_embeds(tokens.input_ids, tokens.attention_mask)

    @staticmethod
    def encode_prompt_pair(
        *,
        prompt: str,
        negative_prompt: str | None,
        guidance: float,
        tokenizer: Tokenizer,
        text_encoder: Krea2TextEncoder | None,
        prompt_cache: MutableMapping[tuple[str, str | None, float], tuple[mx.array, mx.array | None]],
    ) -> tuple[mx.array, mx.array | None]:
        cache_key = (prompt, negative_prompt, guidance)
        hit, cached = PromptCache.get_cached(prompt_cache, cache_key)
        if hit and cached is not None:
            return cached
        PromptCache.require_encoder(text_encoder)
        assert text_encoder is not None

        embeds = Krea2PromptEncoder.encode_prompt(prompt, tokenizer, text_encoder)
        neg_embeds = None
        if guidance != 1.0:
            neg = negative_prompt if negative_prompt and negative_prompt.strip() else " "
            neg_embeds = Krea2PromptEncoder.encode_prompt(neg, tokenizer, text_encoder)

        return PromptCache.store(prompt_cache, cache_key, (embeds, neg_embeds))
