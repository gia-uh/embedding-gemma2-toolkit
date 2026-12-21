"""Task-instruction prefixes for EmbeddingGemma 2 (text only).

The model card documents two families of text prefixes:

* **Asymmetric** (search, QA, fact checking, code): the query uses
  ``task: <name> | query: {text}`` and documents use
  ``title: {title or none} | text: {text}``.
* **Symmetric** (classification, clustering, sentence similarity): every text
  receives the same ``task: <name> | query: {text}`` prefix.

Media (image, audio, video) never receive a prefix. ``universal``/``none``
means "no prefix": the default, task-agnostic mode recommended by this toolkit.
"""

from __future__ import annotations

from typing import Any

from .errors import InvalidRequestError

#: Canonical task names in catalog/API order.
TASKS: tuple[str, ...] = (
    "universal",
    "search",
    "qa",
    "fact_check",
    "code",
    "classification",
    "clustering",
    "similarity",
)

_ALIASES: dict[str, str] = {
    "": "universal",
    "none": "universal",
    "raw": "universal",
    "question_answering": "qa",
    "question-answering": "qa",
    "question answering": "qa",
    "fact_checking": "fact_check",
    "fact-checking": "fact_check",
    "fact-check": "fact_check",
    "fact checking": "fact_check",
    "code_retrieval": "code",
    "code-retrieval": "code",
    "code retrieval": "code",
    "code_search": "code",
    "sentence_similarity": "similarity",
    "sentence-similarity": "similarity",
    "sentence similarity": "similarity",
}

#: Per-task formats. ``symmetric`` tasks use ``prefix`` on every side.
RECIPES: dict[str, dict[str, Any]] = {
    "universal": {"symmetric": True, "prefix": None},
    "search": {
        "symmetric": False,
        "query": "task: search result | query: {text}",
        "document": "title: {title} | text: {text}",
        "label": "web / document search",
    },
    "qa": {
        "symmetric": False,
        "query": "task: question answering | query: {text}",
        "document": "title: {title} | text: {text}",
        "label": "question answering",
    },
    "fact_check": {
        "symmetric": False,
        "query": "task: fact checking | query: {text}",
        "document": "title: {title} | text: {text}",
        "label": "fact checking",
    },
    "code": {
        "symmetric": False,
        "query": "task: code retrieval | query: {text}",
        "document": "title: {title} | text: {text}",
        "label": "code search",
    },
    "classification": {
        "symmetric": True,
        "prefix": "task: classification | query: {text}",
        "label": "text classification",
    },
    "clustering": {
        "symmetric": True,
        "prefix": "task: clustering | query: {text}",
        "label": "clustering",
    },
    "similarity": {
        "symmetric": True,
        "prefix": "task: sentence similarity | query: {text}",
        "label": "semantic similarity",
    },
}


def normalize_task(task: str | None) -> str:
    """Return the canonical task name; ``None`` means ``universal``."""
    if task is None:
        return "universal"
    if not isinstance(task, str):
        raise InvalidRequestError(
            f"task must be a string or None, got {type(task).__name__}"
        )
    key = task.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in RECIPES:
        raise InvalidRequestError(
            f"unknown task {task!r}; supported tasks: {', '.join(TASKS)}"
        )
    return key


def is_symmetric(task: str) -> bool:
    return bool(RECIPES[normalize_task(task)].get("symmetric"))


def normalize_role(task: str, role: str | None) -> str | None:
    """Validate and normalize the role for a task.

    * universal: roles are not applicable; returns ``None``.
    * asymmetric: ``"query"`` or ``"document"`` is required.
    * symmetric: ``None``/``"element"``/``"query"``/``"document"`` are accepted;
      the prefix is identical on every side, so the result keeps the normalized
      role for metadata.
    """
    task = normalize_task(task)
    if task == "universal":
        return None
    if role is not None and not isinstance(role, str):
        raise InvalidRequestError(
            f"role must be a string or None, got {type(role).__name__}"
        )
    value = None if role is None else role.strip().lower()
    if RECIPES[task]["symmetric"]:
        if value in (None, "", "element", "item", "text"):
            return "element"
        if value in ("query", "document"):
            return value
        raise InvalidRequestError(
            f"task {task!r} is symmetric; role must be None, 'query' or 'document', got {role!r}"
        )
    if value not in ("query", "document"):
        raise InvalidRequestError(
            f"task {task!r} is asymmetric; pass role='query' or role='document', got {role!r}"
        )
    return value


def format_title(title: str | None) -> str:
    if title is None:
        return "none"
    if not isinstance(title, str):
        title = str(title)
    cleaned = " ".join(title.split()).strip()
    return cleaned or "none"


def format_text(
    text: str,
    *,
    task: str | None = None,
    role: str | None = None,
    title: str | None = None,
) -> str:
    """Apply the task recipe to a text. Universal returns the text untouched."""
    if not isinstance(text, str):
        raise InvalidRequestError(f"text must be a string, got {type(text).__name__}")
    if not text.strip():
        raise InvalidRequestError("text cannot be empty")
    normalized = normalize_task(task)
    if normalized == "universal":
        return text
    normalized_role = normalize_role(normalized, role)
    recipe = RECIPES[normalized]
    if recipe["symmetric"]:
        return recipe["prefix"].format(text=text)
    if normalized_role == "query":
        return recipe["query"].format(text=text)
    return recipe["document"].format(title=format_title(title), text=text)


def recipe_payload(task: str | None = None, role: str | None = None) -> dict[str, Any]:
    """Serializable description of a recipe, used in manifests and model cards."""
    normalized = normalize_task(task)
    recipe = RECIPES[normalized]
    payload: dict[str, Any] = {
        "task": normalized,
        "symmetric": bool(recipe.get("symmetric")),
        "prefixes_text_only": True,
    }
    if normalized == "universal":
        return payload
    normalized_role = normalize_role(normalized, role)
    if recipe.get("symmetric"):
        payload["format"] = recipe["prefix"]
        payload["role"] = normalized_role
    else:
        payload["format"] = recipe[normalized_role]  # type: ignore[index]
        payload["role"] = normalized_role
    return payload


def list_tasks() -> tuple[str, ...]:
    return TASKS


__all__ = [
    "RECIPES",
    "TASKS",
    "format_text",
    "format_title",
    "is_symmetric",
    "list_tasks",
    "normalize_role",
    "normalize_task",
    "recipe_payload",
]
