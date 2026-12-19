"""Small, dependency-free helpers for selecting RxR instruction languages."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

ALL_RXR_LANGUAGES = "*"


def normalize_rxr_languages(
    value: Any,
    *,
    default: Iterable[str] = ("en-IN",),
) -> tuple[str, ...]:
    """Normalize a scalar/list config value into an ordered language tuple."""

    if value is None:
        raw_values = list(default)
    elif isinstance(value, str):
        raw_values = value.split(",")
    elif isinstance(value, Iterable) and not isinstance(value, Mapping):
        raw_values = []
        for item in value:
            raw_values.extend(str(item).split(","))
    else:
        raw_values = [str(value)]

    languages: list[str] = []
    seen: set[str] = set()
    for item in raw_values:
        language = str(item).strip()
        if not language or language in seen:
            continue
        if language == ALL_RXR_LANGUAGES:
            return (ALL_RXR_LANGUAGES,)
        seen.add(language)
        languages.append(language)

    if languages:
        return tuple(languages)
    return tuple(str(item).strip() for item in default if str(item).strip())


def filter_rxr_episodes(
    episodes: Iterable[Mapping[str, Any]],
    languages: Any,
) -> list[Mapping[str, Any]]:
    """Return episodes whose instruction language is selected."""

    selected = normalize_rxr_languages(languages)
    if ALL_RXR_LANGUAGES in selected:
        return [episode for episode in episodes if isinstance(episode, Mapping)]
    selected_set = set(selected)
    filtered: list[Mapping[str, Any]] = []
    for episode in episodes:
        if not isinstance(episode, Mapping):
            continue
        instruction = episode.get("instruction")
        if (
            isinstance(instruction, Mapping)
            and str(instruction.get("language") or "").strip() in selected_set
        ):
            filtered.append(episode)
    return filtered


def rxr_language_label(languages: Any) -> str:
    """Return a filesystem-safe deterministic label for selected languages."""

    selected = normalize_rxr_languages(languages)
    if selected == (ALL_RXR_LANGUAGES,):
        return "all"
    return "_".join(language.replace("/", "-") for language in selected)
