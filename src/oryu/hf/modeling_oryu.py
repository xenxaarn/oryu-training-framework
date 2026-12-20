"""Transformers AutoModel integration for Oryu, designed for Hub remote-code loading."""

from __future__ import annotations

import torch
from torch.nn import functional as F
from transformers import PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_oryu import OryuConfig
from .modeling_oryu_native import OryuNativeLM


class OryuForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = OryuConfig
    base_model_prefix = "model"
    main_input_name = "input_ids"
    _tied_weights_keys = ["model.lm_head.weight"]

    def __init__(self, config: OryuConfig):
        super().__init__(config)
        config.validate()
        self.model = OryuNativeLM(config)
        self.tie_weights()

    def get_input_embeddings(self):
        return self.model.token_embeddings

    def set_input_embeddings(self, value):
        self.model.token_embeddings = value
        self.tie_weights()

    def get_output_embeddings(self):
        return self.model.lm_head

    def set_output_embeddings(self, value):
        self.model.lm_head = value
        self.tie_weights()

    def tie_weights(self):
        if getattr(self.config, "tie_word_embeddings", True) and hasattr(self, "model"):
            self.model.lm_head.weight = self.model.token_embeddings.weight

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ):
        if input_ids is None:
            raise ValueError("input_ids are required; inputs_embeds are not supported.")
        if attention_mask is not None and not bool(torch.all(attention_mask == 1)):
            raise ValueError(
                "Oryu currently supports unpadded batches only; pass one sequence or batch equal-length sequences."
            )
        logits, _ = self.model(input_ids)
        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids.")
            # Hugging Face causal-LM convention: logits at t predict labels at t+1.
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=None)

    def prepare_inputs_for_generation(self, input_ids, attention_mask=None, **kwargs):
        if attention_mask is not None and not bool(torch.all(attention_mask == 1)):
            raise ValueError("Oryu generation currently requires unpadded prompts.")
        return {"input_ids": input_ids}
