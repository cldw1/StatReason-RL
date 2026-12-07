"""Versioned GSM8K scalar reward with conservative terminal unit suffixes.

V1 remains immutable and is always evaluated alongside V2. V2 retains the
single complete boxed answer, original numeric grammar/tolerance and EOS
requirements. It only relaxes the terminal suffix, not the numeric value.
"""
from dataclasses import dataclass
import re

from src.rewards.numeric import Verification, completion_text
from src.rewards.reference_math import verify_boxed_completion


PROTOCOL = "boxed_scalar_v2_terminal_unit"

# Ordinary measurement units, not quantities, equations, or executable text.
# Percent is intentionally excluded: it changes the scalar's interpretation.
KNOWN_UNITS = frozenset("""
dollar dollars cent cents euro euros pound pounds penny pennies pence
yen yuan rupee rupees hour hours minute minutes second seconds day days
week weeks month months year years mile miles kilometer kilometers kilometre
kilometres meter meters metre metres centimeter centimeters centimetre
centimetres millimeter millimeters millimetre millimetres inch inches foot
feet yard yards gram grams kilogram kilograms milligram milligrams ounce
ounces ton tons tonne tonnes liter liters litre litres milliliter milliliters
millilitre millilitres gallon gallons quart quarts pint pints cup cups
km m cm mm mi ft in yd kg g mg lb lbs oz ml l mph kph usd eur gbp
degree degrees °c °f
""".split()) | frozenset({"square feet", "square meters", "square metres",
                         "square inches", "cubic feet", "cubic meters", "cubic metres"})

# Open-class counted objects can vary across GSM8K. A short phrase may be
# accepted only when it is explicitly grounded in the question's "how many"
# wording. Exclude connectives, predicates and ambiguous answer language.
MODIFIERS = frozenset({"more", "fewer", "additional"})
BLOCKED = frozenset("""
a an the of to for from in on at by with as and or but than then if because
after before instead actually however therefore hence thus is are was were
be been being have has had do does did will would can could should must
not no never none neither nor except wrong incorrect false true correct
answer answers solution result results equal equals otherwise approximately
about maybe only exactly total final it he she they you we i
""".split())
SUFFIX = re.compile(
    r"(?:\$\$|\$|\\\)|\\\])?[ \t]*(?P<unit>[A-Za-z]+(?:[ \t]+[A-Za-z]+){0,3}|°[CFcf])[ \t]*[.。]?"
)


@dataclass(frozen=True)
class BoxedAssessment:
    original: Verification
    relaxed: Verification
    unit_suffix: str | None = None
    unit_rule: str | None = None


def _unit_rule(unit: str, question: str) -> str | None:
    words = unit.casefold().split()
    if words and words[0] in MODIFIERS:
        words = words[1:]
    if not words or len(words) > 3 or any(w in BLOCKED or w in MODIFIERS for w in words):
        return None
    phrase = " ".join(words)
    if phrase in KNOWN_UNITS:
        return "known_measurement_unit"
    # No inferred pluralization or free-text guessing. Match the same words
    # after an explicit how-many request, with optional quantity modifier.
    tokens = r"\s+".join(re.escape(w) for w in words)
    if re.search(r"\bhow\s+many\s+(?:(?:more|fewer|additional)\s+)?" + tokens + r"\b",
                 question, flags=re.I):
        return "question_grounded_count_unit"
    return None


def assess_boxed_completion_v2(completion: str, record: dict, *, truncated=False) -> BoxedAssessment:
    original = verify_boxed_completion(completion, record, truncated=truncated)
    if original.reason != "nonterminal_or_incomplete_boxed_answer" or truncated:
        return BoxedAssessment(original, original)

    # The V1 failure reason also guarantees no multiple/mixed markers or
    # forbidden control characters. Re-check the balanced box boundary so a
    # missing closing brace cannot be repaired into an answer.
    marker = re.search(r"\\boxed\s*\{", completion)
    if marker is None:
        return BoxedAssessment(original, original)
    depth, end = 1, marker.end()
    while end < len(completion) and depth:
        depth += int(completion[end] == "{") - int(completion[end] == "}")
        end += 1
    if depth:
        return BoxedAssessment(original, original)

    suffix = SUFFIX.fullmatch(completion[end:].strip())
    if suffix is None:
        return BoxedAssessment(original, original)
    unit = " ".join(suffix.group("unit").split())
    rule = _unit_rule(unit, str(record.get("question", "")))
    if rule is None:
        return BoxedAssessment(original, original)

    # Strip ONLY the validated suffix and delegate all numeric parsing and
    # correctness to the exact original verifier. Do not select another number.
    relaxed = verify_boxed_completion(completion[:end], record)
    if not relaxed.format_valid:
        return BoxedAssessment(original, original)
    return BoxedAssessment(original, relaxed, unit, rule)


def verify_boxed_completion_v2(completion: str, record: dict, *, truncated=False) -> Verification:
    """V2 binary numeric reward under the versioned unit-suffix protocol."""
    return assess_boxed_completion_v2(completion, record, truncated=truncated).relaxed


class ReferenceMathRewardV2:
    """TRL-compatible reward adapter, retaining the original-format metric."""
    __name__ = "boxed_scalar_v2_terminal_unit"

    def __init__(self, records, eos_ids):
        self.records = records
        self.eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)
        if not self.eos_ids:
            raise ValueError("EOS IDs required for truncation checks")
        self.last_rows = []

    def __call__(self, completions, completion_ids, record_id, **kwargs):
        rows = []
        for text, ids, key in zip(completions, completion_ids, record_id, strict=True):
            completion = completion_text(text)
            result = assess_boxed_completion_v2(completion, self.records[key],
                                               truncated=not any(int(t) in self.eos_ids for t in ids))
            rows.append({"id": key, "completion": completion, "verification": result.relaxed.to_dict(),
                         "original_verification": result.original.to_dict(), "unit_suffix": result.unit_suffix,
                         "unit_rule": result.unit_rule, "reward": result.relaxed.reward,
                         "answer_protocol": PROTOCOL})
        self.last_rows = rows
        return [r["reward"] for r in rows]
