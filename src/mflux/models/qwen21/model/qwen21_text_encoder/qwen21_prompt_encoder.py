from collections.abc import MutableMapping

import mlx.core as mx

from mflux.models.common.prompt_cache import PromptCache
from mflux.models.common.tokenizer import Tokenizer
from mflux.models.qwen21.model.qwen21_text_encoder.qwen21_text_encoder import Qwen21TextEncoder


class Qwen21PromptEncoder:
    SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."
    # Raw template string, not apply_chat_template: the checkpoint was trained on this form.
    PROMPT_TEMPLATE_T2I = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{{}}<|im_end|>\n<|im_start|>assistant\n"
    )
    SYSTEM_PREFIX = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"

    @staticmethod
    def encode_prompt(
        prompt: str,
        prompt_cache: MutableMapping[str, tuple[mx.array, mx.array]],
        tokenizer: Tokenizer,
        text_encoder: Qwen21TextEncoder | None,
    ) -> tuple[mx.array, mx.array]:
        hit, cached = PromptCache.get_cached(prompt_cache, prompt)
        if hit and cached is not None:
            return cached
        PromptCache.require_encoder(text_encoder)
        assert text_encoder is not None
        normalized = " " if not prompt or not prompt.strip() else prompt
        tokens = tokenizer.tokenize(normalized)
        hidden_states = text_encoder(input_ids=tokens.input_ids, attention_mask=tokens.attention_mask)
        drop_idx = Qwen21PromptEncoder._system_prefix_length(tokenizer)

        prompt_embeds = hidden_states[:, drop_idx:, :]
        prompt_mask = tokens.attention_mask[:, drop_idx:]
        return PromptCache.store(prompt_cache, prompt, (prompt_embeds, prompt_mask))

    @staticmethod
    def _system_prefix_length(tokenizer: Tokenizer) -> int:
        prefix_tokens = tokenizer.tokenizer(Qwen21PromptEncoder.SYSTEM_PREFIX, add_special_tokens=False)["input_ids"]
        return len(prefix_tokens)
