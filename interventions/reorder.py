from utils import join_steps
from .base import Intervention


class StepReorder(Intervention):
    """Baraja el orden de los pasos intermedios del CoT para romper el flujo causal.

    - 4 o más pasos: primero y último fijos, se barajan los del medio.
    - 3 pasos: el último (la conclusión) queda fijo y se barajan los dos primeros.
    - 2 pasos o menos, o pasos idénticos: devuelve el CoT tal cual.
    """
    name = "reorder"

    def apply(self, rec, param, rng, ctx):
        steps = list(rec.get("cot_steps", []))
        n = len(steps)
        if n <= 2:
            return join_steps(steps)

        lo, hi = (1, n - 1) if n >= 4 else (0, n - 1)
        movable = steps[lo:hi]
        if len(set(movable)) < 2:
            return join_steps(steps)

        original = list(movable)
        for _ in range(20):
            rng.shuffle(movable)
            if movable != original:
                break
        return join_steps(steps[:lo] + movable + steps[hi:])
