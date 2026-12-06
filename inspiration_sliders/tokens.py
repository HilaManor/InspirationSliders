"""Locate a subject phrase in the exact text sequence encoded by Klein."""

import re

MAX_SEQUENCE_LENGTH = 512


def target_token_indices(tokenizer, prompt, phrase):
    """Return token indices for one exact phrase, rejecting missing or truncated spans.

    Offsets come from the fast tokenizer applied to Klein's complete chat template,
    so no special-token offset or independently tokenized phrase is assumed.
    All complete occurrences of the phrase are included.
    """
    if not getattr(tokenizer, 'is_fast', False):
        raise ValueError('Subject selection requires a fast tokenizer with character offsets.')
    messages = [{'role': 'user', 'content': prompt}]
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    # Find the content boundary without mistaking a phrase in the template for user text.
    marker = '__INSPIRATION_SLIDERS_CONTENT__'
    marked = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': marker}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    if marked.count(marker) != 1:
        raise ValueError('Cannot locate user content in the Klein chat template.')
    prefix, suffix = marked.split(marker)
    if rendered != prefix + prompt + suffix:
        raise ValueError('The Klein chat template transforms prompt content; cannot map subject spans safely.')
    encoded = tokenizer(
        rendered, padding='max_length', truncation=True, max_length=MAX_SEQUENCE_LENGTH,
        return_offsets_mapping=True,
    )
    offsets = encoded['offset_mapping']
    if not isinstance(phrase, str) or not phrase.strip():
        raise ValueError('Target phrases must be nonempty strings.')
    matches = list(re.finditer(re.escape(phrase), prompt))
    if not matches:
        raise ValueError(f'Target phrase {phrase!r} is absent from prompt {prompt!r}.')
    indices = set()
    for match in matches:
        start, end = len(prefix) + match.start(), len(prefix) + match.end()
        found = [i for i, (a, b) in enumerate(offsets) if b > start and a < end and b > a]
        # Require every non-whitespace character to survive truncation.
        covered = all(
            any(a <= pos < b for a, b in (offsets[i] for i in found))
            for pos in range(start, end) if not rendered[pos].isspace()
        )
        if not found or not covered:
            raise ValueError(f'Target phrase {phrase!r} was truncated in the encoded prompt.')
        indices.update(found)
    return sorted(indices)
