from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from kaggle_architect.config import get_settings

logger = logging.getLogger(__name__)

_api_instance: Any = None


def _list_files(base_dir: Path) -> list[str]:
    return [str(path.relative_to(base_dir)) for path in base_dir.rglob("*") if path.is_file()]


def _kernel_url(username: str, slug: str) -> str:
    return f"https://www.kaggle.com/code/{username}/{slug}"


def get_kaggle_api() -> Any:
    global _api_instance
    if _api_instance is not None:
        return _api_instance

    from kaggle.api.kaggle_api_extended import KaggleApi

    settings = get_settings()

    if settings.kaggle_username and settings.kaggle_key:
        os.environ["KAGGLE_USERNAME"] = settings.kaggle_username
        os.environ["KAGGLE_KEY"] = settings.kaggle_key

    api = KaggleApi()
    api.authenticate()

    _api_instance = api
    return api


def ensure_data_dir(subdir: str = "") -> Path:
    settings = get_settings()
    base = Path(settings.kaggle_data_dir)
    target = base / subdir if subdir else base
    target.mkdir(parents=True, exist_ok=True)
    return target


def list_competitions(
    search: str = "",
    category: str = "all",
    sort_by: str = "latestDeadline",
    page: int = 1,
) -> list[dict[str, Any]]:
    api = get_kaggle_api()
    competitions = api.competitions_list(
        search=search if search else None,
        category=category,
        sort_by=sort_by,
        page=page,
    )
    result = []
    for c in competitions:
        result.append(
            {
                "slug": getattr(c, "slug", ""),
                "title": getattr(c, "title", ""),
                "description": getattr(c, "description", "")[:200],
                "reward": getattr(c, "reward", ""),
                "deadline": str(getattr(c, "deadline", "")),
                "enabled_date": str(getattr(c, "enabled_date", "")),
                "team_count": getattr(c, "team_count", 0),
                "url": f"https://www.kaggle.com/competitions/{getattr(c, 'slug', '')}",
            }
        )
    return result


def list_competition_files(competition: str) -> list[dict[str, Any]]:
    api = get_kaggle_api()
    files = api.competition_list_files(competition)
    return [
        {
            "name": getattr(f, "name", ""),
            "size": getattr(f, "totalBytes", 0),
            "creation_date": str(getattr(f, "creationDate", "")),
        }
        for f in files
    ]


def download_competition(
    competition: str,
    file_name: str | None = None,
) -> str:
    data_dir = ensure_data_dir(competition)
    api = get_kaggle_api()
    api.competition_download_files(
        competition=competition,
        path=str(data_dir),
        file_name=file_name,
        force=True,
        quiet=True,
    )
    file_list = _list_files(data_dir)
    return f"Downloaded to {data_dir}: {', '.join(file_list)}"


def download_dataset(
    dataset: str,
    file_name: str | None = None,
) -> str:
    data_dir = ensure_data_dir(f"datasets/{dataset.replace('/', '_')}")
    api = get_kaggle_api()
    api.dataset_download_files(
        dataset=dataset,
        path=str(data_dir),
        file_name=file_name,
        force=True,
        quiet=True,
        unzip=True,
    )
    file_list = _list_files(data_dir)
    return f"Downloaded to {data_dir}: {', '.join(file_list)}"


def submit_competition(
    competition: str,
    file_path: str,
    message: str = "Submitted via Kaggle Architect",
) -> str:
    api = get_kaggle_api()
    api.competition_submit(
        competition=competition,
        file_name=file_path,
        message=message,
    )
    return f"Successfully submitted {file_path} to {competition}"


def get_leaderboard(competition: str) -> list[dict[str, Any]]:
    api = get_kaggle_api()
    results = api.competition_leaderboard_view(competition)
    leaderboard = []
    for entry in results[:20]:
        leaderboard.append(
            {
                "team": getattr(entry, "team_name", ""),
                "score": getattr(entry, "score", 0),
                "rank": getattr(entry, "rank", 0),
            }
        )
    return leaderboard


def list_submissions(competition: str) -> list[dict[str, Any]]:
    api = get_kaggle_api()
    submissions = api.competition_submissions(competition)
    result = []
    for s in submissions:
        result.append(
            {
                "file": getattr(s, "file_name", ""),
                "description": getattr(s, "description", ""),
                "date": str(getattr(s, "date", "")),
                "status": getattr(s, "status", ""),
                "public_score": getattr(s, "public_score", None),
                "private_score": getattr(s, "private_score", None),
            }
        )
    return result


def push_kernel(
    code: str,
    slug: str = "",
    title: str = "Kaggle Architect Kernel",
    competition: str = "",
    dataset_slugs: list[str] | None = None,
    language: str = "python",
    kernel_type: str = "script",
    accelerator: str = "",
    is_private: bool = True,
) -> dict[str, Any]:
    settings = get_settings()
    username = settings.kaggle_username or os.environ.get("KAGGLE_USERNAME", "unknown")
    slug = slug or f"kaggle-architect-{competition or 'kernel'}"

    kernel_dir = ensure_data_dir(f"kernels/{slug}")
    script_path = kernel_dir / "script.py"
    script_path.write_text(code, encoding="utf-8")

    metadata = {
        "id": f"{username}/{slug}",
        "title": title,
        "code_file": "script.py",
        "language": language,
        "kernel_type": kernel_type,
        "is_private": str(is_private).lower(),
        "enable_gpu": "true" if accelerator and "gpu" in accelerator.lower() else "false",
        "enable_tpu": "true" if accelerator and "tpu" in accelerator.lower() else "false",
        "enable_internet": "true",
        "keywords": ["kaggle-architect"],
        "dataset_sources": dataset_slugs or [],
        "competition_sources": [competition] if competition else [],
    }

    metadata_path = kernel_dir / "kernel-metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    api = get_kaggle_api()
    api.kernels_push_cli(str(kernel_dir))

    kernel_ref = f"{username}/{slug}"
    kernel_url = _kernel_url(username, slug)
    return {
        "status": "pushed",
        "slug": slug,
        "kernel_ref": kernel_ref,
        "url": kernel_url,
        "kernel_dir": str(kernel_dir),
        "message": f"Kernel pushed successfully. URL: {kernel_url}",
    }


def push_kernel_version(kernel_dir: str, code: str) -> dict[str, Any]:
    kernel_path = Path(kernel_dir)
    script_path = kernel_path / "script.py"
    script_path.write_text(code, encoding="utf-8")

    api = get_kaggle_api()
    api.kernels_push_cli(str(kernel_path))

    metadata_path = kernel_path / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    kernel_ref = metadata.get("id", "unknown")
    slug = kernel_ref.split("/")[-1] if "/" in kernel_ref else kernel_ref
    username = kernel_ref.split("/")[0] if "/" in kernel_ref else "unknown"
    kernel_url = _kernel_url(username, slug)

    return {
        "status": "version_pushed",
        "kernel_ref": kernel_ref,
        "url": kernel_url,
        "message": f"New kernel version pushed. URL: {kernel_url}",
    }


def get_kernel_output(
    kernel: str,
    file_pattern: str | None = None,
) -> str:
    data_dir = ensure_data_dir(f"kernels_output/{kernel.replace('/', '_')}")
    api = get_kaggle_api()
    kwargs: dict[str, Any] = {
        "kernel": kernel,
        "path": str(data_dir),
        "force": True,
        "quiet": True,
    }
    if file_pattern:
        kwargs["file_pattern"] = file_pattern

    api.kernels_output(**kwargs)
    file_list = _list_files(data_dir)
    return (
        f"Output downloaded to {data_dir}: {', '.join(file_list)}"
        if file_list
        else "No output files found."
    )


def get_kernel_status(kernel: str) -> dict[str, Any]:
    api = get_kaggle_api()
    status = api.kernel_status(kernel)
    status_str = str(status)
    return {
        "kernel": kernel,
        "status": status_str,
        "is_running": status_str in ("running", "1", "Status.running"),
        "is_complete": status_str in ("complete", "2", "Status.complete"),
        "has_error": status_str
        in ("error", "3", "Status.error", "cancelled", "4", "Status.cancelled"),
    }


def get_kernel_log(kernel: str) -> str:
    data_dir = ensure_data_dir(f"kernels_output/{kernel.replace('/', '_')}")
    api = get_kaggle_api()
    try:
        api.kernels_output(
            kernel=kernel,
            path=str(data_dir),
            force=True,
            quiet=True,
        )
    except Exception:
        pass
    for f in data_dir.rglob("*.log"):
        return f.read_text(encoding="utf-8", errors="replace")
    for f in data_dir.rglob("*"):
        if f.is_file():
            return f.read_text(encoding="utf-8", errors="replace")[:5000]
    return "No log output available."
