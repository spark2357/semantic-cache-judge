"""Punctuation splitter with the MaxSimSplitter interface, no checkpoint needed.

It cuts at the punctuation tokens the RL policy chooses from (at most max_segments cuts),
so only the split points differ from MVR-Cache. max_segments=0 keeps each prompt whole.
"""

from types import SimpleNamespace

import torch

from vcache.vcache_core.splitter.embedding_model import EmbeddingModel
from vcache.vcache_core.splitter.MaxSimSplitter import MaxSimSplitter

# Same characters as AdaptedPointerNetworkPolicy._init_punctuation_ids.
PUNCT_CHARS = [",", ".", "!", "?", ":", ";", "，", "。", "！", "？", "：", "；"]


def punctuation_positions(input_ids, length, punct_ids):
    """Punctuation positions, excluding [CLS] and a final mark right before [SEP]."""
    ids = input_ids[:length].tolist()
    return [p for p in range(1, length - 2) if ids[p] in punct_ids]


class RulePunctuationSplitter(MaxSimSplitter):
    def __init__(self, device="cpu", embedding_model=None, *, max_segments=4, overlap_tokens=0,
                 include_full_embedding=False):
        # MaxSimSplitter.__init__ loads the RL checkpoint, so it is not called.
        self.device = torch.device(device)
        self.max_segments = max_segments
        self.overlap_tokens = max(0, overlap_tokens)
        self.include_full_embedding = include_full_embedding
        self.embedding_model = embedding_model or EmbeddingModel()
        self.embedding_model.model.to(self.device)
        tok = self.embedding_model.tokenizer
        self.generator = SimpleNamespace(tokenizer=tok, lm=self.embedding_model.model)
        self._punct_ids = {i for i in tok.convert_tokens_to_ids(PUNCT_CHARS) if i != tok.unk_token_id}

    def split_text_return_maxsim_tensor_from_encoded(self, enc):
        length = int(enc["length"])
        cuts = punctuation_positions(enc["input_ids"], length, self._punct_ids)[: self.max_segments]
        segments, full = self._segment_embeds_from_pointers(
            enc["token_emb"], length, cuts, overlap_tokens=self.overlap_tokens
        )
        if self.include_full_embedding:
            segments = torch.cat([segments, full], dim=0)
        return segments.to(dtype=torch.float32)

    def split_pair_return_maxsim_tensors_from_encoded(self, enc_a, enc_b):
        return (self.split_text_return_maxsim_tensor_from_encoded(enc_a),
                self.split_text_return_maxsim_tensor_from_encoded(enc_b))

    def split_pair_return_maxsim_tensors(self, text_a, text_b):
        return self.split_pair_return_maxsim_tensors_from_encoded(self.encode_text(text_a), self.encode_text(text_b))
