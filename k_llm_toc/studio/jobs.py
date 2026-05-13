from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from k_llm_toc.studio.job_runner import (
    get_job as get_platform_job,
    list_jobs as list_platform_jobs,
    start_platform_job,
)


@dataclass
class StudioJob:
    """Legacy shape expected by older dashboard fragments."""

    job_id: str
    run_id: str
    template_id: str
    prompt: str
    status: str
    started_at_ms: int | None = None
    ended_at_ms: int | None = None
    exit_code: int | None = None
    log_path: str | None = None


def list_jobs() -> list[StudioJob]:
    out: list[StudioJob] = []
    for j in list_platform_jobs():
        out.append(
            StudioJob(
                job_id=j.job_id,
                run_id=j.run_id,
                template_id=j.template_id,
                prompt=j.prompt,
                status=j.state,
                log_path=j.log_path,
            )
        )
    return out


def start_job(
    *, job_id: str, run_id: str, template_id: str, prompt: str, params: Optional[Dict[str, Any]] = None
) -> StudioJob:
    p = dict(params or {})
    job = start_platform_job(
        job_id=job_id,
        run_id=run_id,
        template_id=template_id,
        prompt=prompt,
        **p,
    )
    return StudioJob(
        job_id=job.job_id,
        run_id=job.run_id,
        template_id=job.template_id,
        prompt=job.prompt,
        status=job.state,
        log_path=job.log_path,
    )


def get_job(job_id: str) -> StudioJob:
    j = get_platform_job(job_id)
    return StudioJob(
        job_id=j.job_id,
        run_id=j.run_id,
        template_id=j.template_id,
        prompt=j.prompt,
        status=j.state,
        log_path=j.log_path,
    )
