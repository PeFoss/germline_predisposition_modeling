"""EHR tokenization with exact MedRep placeholder alignment."""

from __future__ import annotations

from ..config.constants import MEDREP_TOKEN


def tokenize_ehr(text, rows, tokenizer, max_length):
    encoded = tokenizer(
        text, add_special_tokens=True, truncation=False, return_attention_mask=False
    )
    ids = list(encoded["input_ids"])
    marker = tokenizer.convert_tokens_to_ids(MEDREP_TOKEN)
    positions = [i for i, token in enumerate(ids) if token == marker]
    if len(positions) != len(rows):
        raise ValueError("EHR placeholder count does not match MedRep row count.")
    if len(ids) > max_length:
        # Keep the earliest history and a final SEP token inside the budget.
        ids = ids[: max_length - 1] + [tokenizer.sep_token_id]
    retained = [
        (position, row)
        for position, row in zip(positions, rows)
        if position < len(ids) and ids[position] == marker
    ]
    return ids, retained
