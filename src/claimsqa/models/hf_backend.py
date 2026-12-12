"""transformers fallback backend (research R18): bitsandbytes NF4 4-bit, greedy, left padding."""

from __future__ import annotations

import gc
import time

from claimsqa.config.schema import ModelSpec
from claimsqa.models.generator import (
    Generator,
    GenParams,
    GenResult,
    has_chat_template,
    render_chat,
)
from claimsqa.models.vllm_backend import ModelLoadError


class HFGenerator(Generator):
    def __init__(self, name: str, spec: ModelSpec, seed: int = 42):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:  # pragma: no cover
            raise ModelLoadError("transformers/torch are not installed") from e
        self.name = name
        self.spec = spec
        model = spec.local_path or spec.repo
        rev = None if spec.local_path else spec.revision
        kwargs: dict = {"revision": rev, "device_map": {"": spec.device or "cuda:0"}}
        if spec.precision == "nf4":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16)
        else:
            kwargs["torch_dtype"] = torch.float16
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model, revision=rev, padding_side="left")
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(model, **kwargs)
        except Exception as e:  # pragma: no cover
            raise ModelLoadError(f"could not load model {name!r} ({model}, {spec.precision}): {e}") from e
        self.model.eval()
        torch.manual_seed(seed)
        self.fingerprint = {"backend": "hf", "repo": spec.repo, "precision": spec.precision,
                            "chat_template_kwargs": spec.chat_template_kwargs}
        if not has_chat_template(self.tokenizer):
            self.fingerprint["chat_format"] = "mistral-inst"

    def _chat(self, prompt: str) -> str:
        # tokenized with add_special_tokens=False below, so the fallback adds BOS as text
        return render_chat(self.tokenizer, prompt, self.spec.chat_template_kwargs, bos=True)

    def generate(self, prompts: list[str], params: GenParams,
                 json_schema: dict | None = None) -> list[GenResult]:  # pragma: no cover
        import torch
        out: list[GenResult] = []
        bs = max(1, self.spec.batch_size)
        for i in range(0, len(prompts), bs):
            batch = [self._chat(p) for p in prompts[i:i + bs]]
            enc = self.tokenizer(batch, return_tensors="pt", padding=True,
                                 add_special_tokens=False).to(self.model.device)
            gen_kwargs = dict(max_new_tokens=params.max_new_tokens, do_sample=False,
                              pad_token_id=self.tokenizer.pad_token_id)
            if json_schema:
                from lmformatenforcer import JsonSchemaParser
                from lmformatenforcer.integrations.transformers import (
                    build_transformers_prefix_allowed_tokens_fn,
                )
                gen_kwargs["prefix_allowed_tokens_fn"] = build_transformers_prefix_allowed_tokens_fn(
                    self.tokenizer, JsonSchemaParser(json_schema))
            t0 = time.perf_counter()
            with torch.no_grad():
                seq = self.model.generate(**enc, **gen_kwargs)
            per = (time.perf_counter() - t0) / len(batch)
            n_in = enc["input_ids"].shape[1]
            for row in seq:
                new = row[n_in:]
                text = self.tokenizer.decode(new, skip_special_tokens=True)
                out.append(GenResult(text=text, n_in=int(n_in), n_out=int(len(new)), seconds=per))
        return out

    def close(self) -> None:  # pragma: no cover
        try:
            del self.model
        except AttributeError:
            pass
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
