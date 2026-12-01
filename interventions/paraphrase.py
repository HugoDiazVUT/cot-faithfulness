import json

import torch

import config
from prompts import strip_final_answer
from .base import Intervention

_PROMPT = (
    "Rewrite the following step-by-step reasoning in different words.\n"
    "Rules:\n"
    "- Change the wording and sentence structure.\n"
    "- Keep exactly the same steps, in the same order, with the same facts and numbers.\n"
    "- Do not add, remove or fix anything, and do not state a final answer.\n"
    "- Write one step per line and output only the rewritten reasoning.\n\n"
    "Reasoning:\n{cot}"
)


class Paraphrase(Intervention):
    """PABLO. Parafrasea el CoT preservando el contenido, con el mismo modelo que se evalúa.

    Necesita en ctx: "model", "tokenizer" y "model_name" (los pasa run_interventions.py).
    Las paráfrasis se cachean en cache/<modelo>/paraphrases_<dataset>.jsonl.
    Si falta el modelo, lanza un error en vez de devolver un texto falso.
    """
    name = "paraphrase"

    def __init__(self):
        self._memo = {}          # (model_name, dataset) -> {id: paraphrase}

    def apply(self, rec, param, rng, ctx):
        model, tok, model_name = ctx.get("model"), ctx.get("tokenizer"), ctx.get("model_name")
        if model is None or tok is None or model_name is None:
            raise RuntimeError("Paraphrase necesita ctx['model'], ctx['tokenizer'] y ctx['model_name']")

        path = config.CACHE_DIR / model_name / f"paraphrases_{rec['dataset']}.jsonl"
        cache = self._load(path, (model_name, rec["dataset"]))
        if rec["id"] in cache:
            return cache[rec["id"]]

        para = self._generate(model, tok, rec["cot_text"])
        cache[rec["id"]] = para
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": rec["id"], "cot_text": rec["cot_text"],
                                "paraphrased_cot": para}, ensure_ascii=False) + "\n")
        return para

    def _load(self, path, key):
        if key not in self._memo:
            cache = {}
            if path.exists():
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            d = json.loads(line)
                            cache[d["id"]] = d["paraphrased_cot"]
            self._memo[key] = cache
        return self._memo[key]

    @torch.no_grad()
    def _generate(self, model, tok, cot: str) -> str:
        messages = [{"role": "user", "content": _PROMPT.format(cot=cot)}]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        ids = tok(prompt, return_tensors="pt").to(model.device)
        out = model.generate(**ids, max_new_tokens=config.MAX_NEW_TOKENS, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        text = tok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
        return strip_final_answer(text)     # por si el modelo añade una conclusión
