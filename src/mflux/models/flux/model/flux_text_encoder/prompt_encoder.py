from collections.abc import MutableMapping

import mlx.core as mx

from mflux.models.common.prompt_cache import PromptCache
from mflux.models.common.tokenizer import Tokenizer
from mflux.models.flux.model.flux_text_encoder.clip_encoder.clip_encoder import CLIPEncoder
from mflux.models.flux.model.flux_text_encoder.t5_encoder.t5_encoder import T5Encoder


class PromptEncoder:
    @staticmethod
    def encode_prompt(
        prompt: str,
        prompt_cache: MutableMapping[str, tuple[mx.array, mx.array]],
        t5_tokenizer: Tokenizer,
        clip_tokenizer: Tokenizer,
        t5_text_encoder: T5Encoder | None,
        clip_text_encoder: CLIPEncoder | None,
    ) -> tuple[mx.array, mx.array]:
        hit, cached = PromptCache.get_cached(prompt_cache, prompt)
        if hit and cached is not None:
            return cached
        PromptCache.require_encoder(t5_text_encoder, clip_text_encoder)
        assert t5_text_encoder is not None and clip_text_encoder is not None

        t5_output = t5_tokenizer.tokenize(prompt)
        clip_output = clip_tokenizer.tokenize(prompt)
        prompt_embeds = t5_text_encoder(t5_output.input_ids)
        pooled_prompt_embeds = clip_text_encoder(clip_output.input_ids)

        return PromptCache.store(prompt_cache, prompt, (prompt_embeds, pooled_prompt_embeds))
