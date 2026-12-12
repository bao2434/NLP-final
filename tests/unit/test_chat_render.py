"""Prompt rendering for tokenizers with and without a chat template."""

from claimsqa.models.generator import has_chat_template, render_chat


class _NoTemplate:
    chat_template = None
    bos_token = "<s>"


class _WithTemplate:
    chat_template = "{{ messages }}"
    bos_token = "<s>"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
        assert tokenize is False and add_generation_prompt is True
        return f"TEMPLATE:{messages[0]['content']}:{kw.get('x', '')}"


def test_tokenizer_without_template_gets_mistral_inst_format():
    tok = _NoTemplate()
    assert not has_chat_template(tok)
    assert render_chat(tok, "Q?") == "[INST] Q? [/INST]"
    assert render_chat(tok, "Q?", bos=True) == "<s>[INST] Q? [/INST]"


def test_tokenizer_template_is_used_with_kwargs():
    tok = _WithTemplate()
    assert has_chat_template(tok)
    assert render_chat(tok, "Q?", {"x": 1}) == "TEMPLATE:Q?:1"
