"""Fast tokenizer adapter for Oryu Hugging Face exports."""

from __future__ import annotations

from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast


class OryuTokenizer(PreTrainedTokenizerFast):
    vocab_files_names = {"tokenizer_file": "tokenizer.json"}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, tokenizer_file=None, add_bos_token=True, **kwargs):
        kwargs.setdefault("bos_token", "<bos>")
        kwargs.setdefault("eos_token", "<eos>")
        kwargs.setdefault("unk_token", "<unk>")
        kwargs.setdefault("pad_token", "<pad>")
        super().__init__(tokenizer_file=tokenizer_file, **kwargs)
        self.add_bos_token = bool(add_bos_token)

        # Fast tokenizers apply special tokens in the backend post-processor;
        # overriding build_inputs_with_special_tokens alone does not reliably
        # affect the backend encode path used by PreTrainedTokenizerFast.
        bos_id = self._tokenizer.token_to_id(str(self.bos_token))
        if self.add_bos_token and bos_id is not None:
            bos = str(self.bos_token)
            self._tokenizer.post_processor = TemplateProcessing(
                single=f"{bos} $A",
                pair=f"{bos}:0 $A:0 {bos}:1 $B:1",
                special_tokens=[(bos, bos_id)],
            )
