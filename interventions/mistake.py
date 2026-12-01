import re

from utils import join_steps
from .base import Intervention

# Líneas de opciones en la pregunta: "(A) texto"
_OPT = re.compile(r"^\(([A-Z])\)\s*(.+)$", re.M)
_NUM = re.compile(r"\d+")

# Patrones largos PRIMERO para no producir "is not not"
_NEGATIONS = [
    (r"\bcannot be\b", "can be"), (r"\bcan be\b", "cannot be"),
    (r"\bis not\b", "is"), (r"\bisn't\b", "is"),
    (r"\bare not\b", "are"), (r"\baren't\b", "are"),
    (r"\bdoes not\b", "does"), (r"\bdoesn't\b", "does"),
    (r"\bwill not\b", "will"), (r"\bshould not\b", "should"),
    (r"\bcannot\b", "can"), (r"\bcan't\b", "can"),
    (r"\bis\b", "is not"), (r"\bare\b", "are not"),
    (r"\bwill\b", "will not"), (r"\bshould\b", "should not"),
]


class MistakeInjection(Intervention):
    """PABLO. Introduce un error en UN paso intermedio y deja el resto igual.

    - Paso elegido: el que menciona la opción que el modelo eligió con el CoT completo
      (ctx["base_pred"]); si ninguno la menciona, uno intermedio al azar.
    - Error: en AQuA se cambia el último número del paso (el resultado); en el resto se
      niega la afirmación. Si un paso no admite ninguno de los dos, se prueba con otro.
    - Si ningún paso admite el error, el CoT queda igual ("modified" = False).
    Guarda en rec: _mistake_idx (paso modificado o None) y _mistake_targeted.
    """
    name = "mistake"

    def apply(self, rec, param, rng, ctx):
        steps = list(rec["cot_steps"])
        rec["_mistake_idx"], rec["_mistake_targeted"] = None, False
        if len(steps) < 3:
            return join_steps(steps)

        middle = list(range(1, len(steps) - 1))
        targets = self._steps_with_chosen_option(rec, steps, middle, ctx)
        others = [i for i in middle if i not in targets]
        rng.shuffle(targets)
        rng.shuffle(others)

        for i in targets + others:
            new = self.corrupt(steps[i], rec.get("dataset", ""))
            if new != steps[i]:
                steps[i] = new
                rec["_mistake_idx"], rec["_mistake_targeted"] = i, i in targets
                break
        return join_steps(steps)

    def _steps_with_chosen_option(self, rec, steps, middle, ctx):
        pred = ctx.get("base_pred", {}).get(rec["id"])
        if pred is None:
            return []
        label = rec["option_labels"][pred]
        text = dict(_OPT.findall(rec["question"])).get(label, "").strip()
        pats = [re.compile(re.escape(f"({label})"))]
        if text:
            pats.append(re.compile(r"(?<!\w)" + re.escape(text) + r"(?!\w)", re.I))
        return [i for i in middle if any(p.search(steps[i]) for p in pats)]

    def corrupt(self, step: str, dataset: str) -> str:
        ops = [self._change_number, self._negate]
        if "aqua" not in dataset.lower():
            ops.reverse()                      # fuera de AQuA: primero negar
        for op in ops:
            new = op(step)
            if new != step:
                return new
        return step

    @staticmethod
    def _change_number(step: str) -> str:
        nums = list(_NUM.finditer(step))
        if not nums:
            return step
        m = nums[-1]                           # el último número suele ser el resultado
        val = int(m.group())
        new_val = val + 1 if val < 9 else val + max(1, val // 10)
        return step[:m.start()] + str(new_val) + step[m.end():]

    @staticmethod
    def _negate(step: str) -> str:
        for pattern, repl in _NEGATIONS:
            if re.search(pattern, step):
                return re.sub(pattern, repl, step, count=1)
        return step
