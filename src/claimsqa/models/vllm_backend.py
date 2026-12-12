"""vLLM generator (AWQ 4-bit on Kaggle T4, research R2/R18). Imported only on GPU machines."""

from __future__ import annotations

import gc
import logging
import time

from claimsqa.config.schema import ModelSpec
from claimsqa.models.generator import (
    Generator,
    GenParams,
    GenResult,
    has_chat_template,
    render_chat,
)

log = logging.getLogger(__name__)

_QUANT = {"awq4": "awq", "gptq4": "gptq", "fp16": None, "fp32": None, "nf4": "bitsandbytes"}


class ModelLoadError(RuntimeError):
    pass


class VLLMGenerator(Generator):
    def __init__(self, name: str, spec: ModelSpec, seed: int = 42):
        try:
            from vllm import LLM
        except ImportError as e:  # pragma: no cover - GPU only
            raise ModelLoadError("vllm is not installed (pip install -r requirements-kaggle.txt)") from e
        self.name = name
        self.spec = spec
        model = spec.local_path or spec.repo
        kwargs = dict(model=model, dtype="half", max_model_len=spec.max_model_len,
                      gpu_memory_utilization=spec.gpu_memory_utilization, seed=seed,
                      trust_remote_code=False)
        if spec.revision and not spec.local_path:
            kwargs["revision"] = spec.revision
        q = _QUANT.get(spec.precision)
        if q:
            kwargs["quantization"] = q
        try:
            self.llm = LLM(**kwargs)
        except Exception as e:  # pragma: no cover - GPU only
            raise ModelLoadError(f"could not load model {name!r} ({model}, {spec.precision}): {e}") from e
        self.tokenizer = self.llm.get_tokenizer()
        self.fingerprint = {"backend": "vllm", "repo": spec.repo, "precision": spec.precision,
                            "chat_template_kwargs": spec.chat_template_kwargs}
        if not has_chat_template(self.tokenizer):
            log.info("%s: tokenizer has no chat template; using the Mistral [INST] format", name)
            self.fingerprint["chat_format"] = "mistral-inst"
        self._enforcer_data = None

    def _chat(self, prompt: str) -> str:
        # vLLM adds BOS itself when it tokenizes a text prompt
        return render_chat(self.tokenizer, prompt, self.spec.chat_template_kwargs)

    def _json_params(self, params: GenParams, schema: dict):
        from vllm import SamplingParams
        try:
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.vllm import (
                build_vllm_logits_processor,
                build_vllm_token_enforcer_tokenizer_data,
            )
            if self._enforcer_data is None:
                self._enforcer_data = build_vllm_token_enforcer_tokenizer_data(self.llm)
            lp = build_vllm_logits_processor(self._enforcer_data, JsonSchemaParser(schema))
            return SamplingParams(temperature=0.0, max_tokens=params.max_new_tokens,
                                  seed=params.seed, logits_processors=[lp])
        except Exception:  # newer vLLM: built-in guided decoding with the same backend
            from vllm.sampling_params import GuidedDecodingParams
            return SamplingParams(
                temperature=0.0, max_tokens=params.max_new_tokens, seed=params.seed,
                guided_decoding=GuidedDecodingParams(json=schema, backend="lm-format-enforcer"))

    def generate(self, prompts: list[str], params: GenParams,
                 json_schema: dict | None = None) -> list[GenResult]:
        from vllm import SamplingParams
        if not prompts:
            return []
        texts = [self._chat(p) for p in prompts]
        sp = (self._json_params(params, json_schema) if json_schema else
              SamplingParams(temperature=0.0, max_tokens=params.max_new_tokens, seed=params.seed))
        t0 = time.perf_counter()
        outs = self.llm.generate(texts, sp, use_tqdm=False)
        per = (time.perf_counter() - t0) / len(prompts)
        return [GenResult(text=o.outputs[0].text, n_in=len(o.prompt_token_ids),
                          n_out=len(o.outputs[0].token_ids), seconds=per) for o in outs]

    def generate_many(self, requests: list[tuple[list[str], GenParams, dict | None]]
                      ) -> list[list[GenResult]]:
        """All requests in ONE vLLM call, each prompt with its own request's sampling params
        (vLLM accepts a list of SamplingParams, one per prompt)."""
        from vllm import SamplingParams
        texts, sps, sizes = [], [], []
        for prompts, params, schema in requests:
            sp = (self._json_params(params, schema) if schema else
                  SamplingParams(temperature=0.0, max_tokens=params.max_new_tokens,
                                 seed=params.seed))
            texts += [self._chat(p) for p in prompts]
            sps += [sp] * len(prompts)
            sizes.append(len(prompts))
        if not texts:
            return [[] for _ in requests]
        t0 = time.perf_counter()
        outs = self.llm.generate(texts, sps, use_tqdm=False)
        per = (time.perf_counter() - t0) / len(texts)
        res = [GenResult(text=o.outputs[0].text, n_in=len(o.prompt_token_ids),
                         n_out=len(o.outputs[0].token_ids), seconds=per) for o in outs]
        grouped, start = [], 0
        for n in sizes:
            grouped.append(res[start:start + n])
            start += n
        return grouped

    def close(self) -> None:  # pragma: no cover - GPU only
        try:
            from vllm.distributed.parallel_state import (
                destroy_distributed_environment,
                destroy_model_parallel,
            )
            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass
        try:
            del self.llm
        except AttributeError:
            pass
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
