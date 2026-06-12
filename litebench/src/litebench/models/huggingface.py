"""HuggingFace backend. Heavy deps (torch/transformers) are imported lazily so
that importing litebench never requires them — install with ``pip install
litebench[hf]`` to use this backend.
"""

from __future__ import annotations

from typing import Any

from ..core.model import LogLikelihood, Model, Response, TokenNLL, register_backend


class HuggingFaceModel(Model):
    capabilities = ("generate", "loglikelihood", "nll")

    def __init__(
        self,
        model_id: str,
        *,
        dtype: str = "bfloat16",
        device: str = "auto",
        use_chat_template: bool = True,
        system_prompt: str | None = None,
        trust_remote_code: bool = False,
    ) -> None:
        import torch  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.dtype = dtype
        self.device = device
        self.use_chat_template = use_chat_template
        self.system_prompt = system_prompt
        self.name = f"hf:{model_id}"

        torch_dtype = getattr(__import__("torch"), dtype, None)
        self._tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            device_map=device,
            trust_remote_code=trust_remote_code,
        )
        self._model.eval()

    def fingerprint(self) -> str:
        return f"hf:{self.model_id}:{self.dtype}"

    def _render(self, prompt: str) -> str:
        if self.use_chat_template and getattr(self._tok, "chat_template", None):
            messages = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": prompt})
            return self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return prompt

    def generate(self, prompt: str, *, max_new_tokens: int = 16, gold: str | None = None) -> Response:
        import torch

        text = self._render(prompt)
        inputs = self._tok(text, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        decoded = self._tok.decode(gen_ids, skip_special_tokens=True)
        return Response(text=decoded.strip(), output_tokens=int(gen_ids.shape[0]))

    def loglikelihood(self, context: str, continuation: str, *, gold: str | None = None) -> LogLikelihood:
        import torch

        ctx_ids = self._tok(context, return_tensors="pt").input_ids
        full_ids = self._tok(context + continuation, return_tensors="pt").input_ids.to(self._model.device)
        cont_len = full_ids.shape[1] - ctx_ids.shape[1]
        if cont_len <= 0:
            return LogLikelihood(logprob=0.0, is_greedy=True)
        with torch.no_grad():
            logits = self._model(full_ids).logits
        log_probs = torch.log_softmax(logits[0, :-1], dim=-1)
        targets = full_ids[0, 1:]
        cont_lp = log_probs[-cont_len:].gather(1, targets[-cont_len:].unsqueeze(1)).squeeze(1)
        greedy = bool((log_probs[-cont_len:].argmax(-1) == targets[-cont_len:]).all().item())
        return LogLikelihood(logprob=float(cont_lp.sum().item()), is_greedy=greedy)

    def token_nll(self, text: str, *, gold: str | None = None) -> TokenNLL:
        import torch

        ids = self._tok(text, return_tensors="pt").input_ids.to(self._model.device)
        if ids.shape[1] < 2:
            return TokenNLL(sum_nll=0.0, n_tokens=1)
        with torch.no_grad():
            logits = self._model(ids).logits
        log_probs = torch.log_softmax(logits[0, :-1], dim=-1)
        targets = ids[0, 1:]
        token_lp = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        nll = -token_lp
        return TokenNLL(sum_nll=float(nll.sum().item()), n_tokens=int(nll.shape[0]))


@register_backend("hf")
def _load(spec: dict[str, Any]) -> Model:
    spec = dict(spec)
    model_id = spec.pop("model_id", None)
    if model_id is None:
        raise ValueError("hf backend requires a 'model_id' (e.g. backend=hf,model_id=gpt2)")
    return HuggingFaceModel(model_id, **spec)
