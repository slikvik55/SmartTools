"""Literal final-output replacements shared by the LLM nodes."""
import re


def parse_output_replacements(rules: str, node_name: str = "SmartH3LLM") -> list[tuple[str, str]]:
    pairs = []
    for number, line in enumerate((rules or "").splitlines(), start=1):
        if not line.strip():
            continue
        match = re.fullmatch(r"\s*\{(.+?)\}\s*,\s*\{(.*)\}\s*", line)
        if not match:
            raise ValueError(
                f"{node_name}: find_replace line {number} must be {{starting words}},{{replacement text}} "
                "with a nonempty search phrase."
            )
        pairs.append((match.group(1), match.group(2)))
    return pairs


def apply_output_replacements(text: str, pairs: list[tuple[str, str]]) -> str:
    for search, replacement in pairs:
        text = text.replace(search, replacement)
    return text
