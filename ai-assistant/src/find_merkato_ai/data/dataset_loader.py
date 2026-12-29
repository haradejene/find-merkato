"""Dataset loading utilities for Dataset.ET, Google FLEURS, and JSONL intents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from find_merkato_ai.utils.logger import get_logger

logger = get_logger(__name__)


def load_intent_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    """Load intent records from a UTF-8 JSONL file.

    Args:
        path: Path to the ``.jsonl`` file.

    Returns:
        List of parsed JSON objects.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If any non-empty line is invalid JSON or not a JSON object.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Intent JSONL file not found: {file_path}")

    records: List[Dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {file_path}:{line_no}: {exc}"
                ) from exc
            if not isinstance(obj, dict):
                raise ValueError(
                    f"Expected JSON object at {file_path}:{line_no}, got {type(obj).__name__}"
                )
            records.append(obj)

    logger.info("Loaded %d intent records from %s", len(records), file_path)
    return records


def save_intent_jsonl(records: Iterable[Dict[str, Any]], path: Path | str) -> Path:
    """Write intent records to a UTF-8 JSONL file.

    Args:
        records: Iterable of record dictionaries.
        path: Destination ``.jsonl`` file path.

    Returns:
        Resolved ``Path`` to the written file.
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with file_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    logger.info("Saved %d intent records to %s", count, file_path)
    return file_path


def load_dataset_et(
    *,
    dataset_id: str = "snapwre/amharic-speech",
    revision: Optional[str] = "v0.2.0",
    cache_dir: Optional[Path | str] = None,
    streaming: bool = False,
) -> Any:
    """Load Dataset.ET (Amharic speech) preserving official train/validation/test splits.

    Dataset.ET (v0.2.0) publishes 16,866 recordings (~51.5 hours, 493 speakers) across
    official ``train``, ``validation``, and ``test`` splits. Official splits are
    preserved as published and must never be randomly re-split.

    Args:
        dataset_id: Hugging Face dataset identifier.
        revision: Optional dataset tag/revision (e.g. ``"v0.2.0"``).
        cache_dir: Optional local directory for Hugging Face cache/download.
        streaming: Whether to stream records instead of downloading all files.

    Returns:
        Hugging Face ``DatasetDict`` containing the published splits.
    """
    from datasets import load_dataset

    logger.info(
        "Loading Dataset.ET (%s, revision=%s, streaming=%s)",
        dataset_id,
        revision,
        streaming,
    )
    kwargs: Dict[str, Any] = {"streaming": streaming}
    if revision:
        kwargs["revision"] = revision
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)

    dataset = load_dataset(dataset_id, **kwargs)
    published_splits = list(dataset.keys())
    logger.info("Dataset.ET loaded with published splits: %s", published_splits)
    return dataset


def load_fleurs_subsets(
    *,
    subsets: Sequence[str] = ("am_et", "en_us"),
    dataset_id: str = "google/fleurs",
    cache_dir: Optional[Path | str] = None,
    streaming: bool = False,
) -> Dict[str, Any]:
    """Load Google FLEURS language subsets (Amharic ``am_et`` and English ``en_us``).

    Inspects each subset's published splits independently without assuming
    identical split counts or schemas to Dataset.ET.

    Args:
        subsets: Sequence of FLEURS language config names.
        dataset_id: Hugging Face dataset identifier.
        cache_dir: Optional local cache directory.
        streaming: Whether to stream records.

    Returns:
        Mapping from FLEURS subset code to loaded ``DatasetDict``.
    """
    from datasets import load_dataset

    loaded: Dict[str, Any] = {}
    for subset in subsets:
        logger.info("Loading Google FLEURS subset '%s' from %s", subset, dataset_id)
        kwargs: Dict[str, Any] = {"streaming": streaming}
        if cache_dir is not None:
            kwargs["cache_dir"] = str(cache_dir)
        ds = load_dataset(dataset_id, subset, **kwargs)
        logger.info("FLEURS '%s' published splits: %s", subset, list(ds.keys()))
        loaded[subset] = ds

    return loaded


def inspect_hf_speech_splits(dataset_dict: Any, dataset_name: str) -> Dict[str, Any]:
    """Inspect split names, row counts, and column schemas of a Hugging Face DatasetDict."""
    summary: Dict[str, Any] = {"dataset_name": dataset_name, "splits": {}}
    for split_name, split_ds in dataset_dict.items():
        info: Dict[str, Any] = {"columns": list(getattr(split_ds, "column_names", []) or [])}
        try:
            info["num_rows"] = len(split_ds)
        except TypeError:
            info["num_rows"] = "streaming"
        summary["splits"][split_name] = info
    return summary
