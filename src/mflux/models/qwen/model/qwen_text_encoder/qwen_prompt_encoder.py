from collections.abc import MutableMapping

import mlx.core as mx

from mflux.models.common.prompt_cache import PromptCache
from mflux.models.common.tokenizer import Tokenizer
from mflux.models.qwen.model.qwen_text_encoder.qwen_text_encoder import QwenTextEncoder


class QwenPromptEncoder:
    @staticmethod
    def encode_prompt(
        prompt: str,
        negative_prompt: str,
        prompt_cache: MutableMapping[tuple[str, str], tuple[mx.array, mx.array, mx.array, mx.array]],
        qwen_tokenizer: Tokenizer,
        qwen_text_encoder: QwenTextEncoder | None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        # Use a space as fallback for empty negative prompt to ensure valid tokenization
        normalized_neg = " " if not negative_prompt or not negative_prompt.strip() else negative_prompt
        cache_key = (prompt, normalized_neg)

        hit, cached = PromptCache.get_cached(prompt_cache, cache_key)
        if hit and cached is not None:
            return cached
        PromptCache.require_encoder(qwen_text_encoder)
        assert qwen_text_encoder is not None

        pos_output = qwen_tokenizer.tokenize(prompt)
        prompt_embeds, prompt_mask = qwen_text_encoder(
            input_ids=pos_output.input_ids, attention_mask=pos_output.attention_mask
        )

        neg_output = qwen_tokenizer.tokenize(normalized_neg)
        neg_prompt_embeds, neg_prompt_mask = qwen_text_encoder(
            input_ids=neg_output.input_ids, attention_mask=neg_output.attention_mask
        )

        result = (prompt_embeds, prompt_mask, neg_prompt_embeds, neg_prompt_mask)
        return PromptCache.store(prompt_cache, cache_key, result)
