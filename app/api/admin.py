"""Admin endpoints for dashboard stats and users."""
from __future__ import annotations

import asyncio
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import func, select, update

from ..core.providers import get_sync_engine
from ..db.tables import (
    rag_chunks_table,
    rag_usage_table,
    users_table,
    vector_chunks_table,
)

router = APIRouter(prefix="/admin", tags=["admin"])


class CollectionStat(BaseModel):
    name: str
    count: int


class UsageByModel(BaseModel):
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    call_count: int


class UsageTimeseriesPoint(BaseModel):
    day: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class AdminStatsResponse(BaseModel):
    rag_chunks_total: int
    rag_chunks_embedded: int
    rag_chunks_deprecated: int
    rag_chunks_by_partition: List[CollectionStat]
    vector_chunks_total: int
    vector_chunks_by_collection: List[CollectionStat]
    rag_usage_total_calls: int
    rag_usage_total_tokens: int
    rag_usage_by_model: List[UsageByModel]
    rag_usage_timeseries: List[UsageTimeseriesPoint]


class UpsertUserRequest(BaseModel):
    github_id: str
    github_login: str
    email: Optional[str] = None
    name: Optional[str] = None
    avatar_url: Optional[str] = None


class UpsertUserResponse(BaseModel):
    user_id: str
    github_login: str
    role: str


@router.get("/collections", response_model=List[CollectionStat])
async def list_collections() -> List[CollectionStat]:
    engine = get_sync_engine()

    def _fetch() -> List[CollectionStat]:
        with engine.begin() as conn:
            rows = conn.execute(
                select(
                    vector_chunks_table.c.collection.label("name"),
                    func.count().label("count"),
                )
                .group_by(vector_chunks_table.c.collection)
                .order_by(func.count().desc())
            ).mappings()
            return [CollectionStat(name=str(r["name"]), count=int(r["count"])) for r in rows]

    return await asyncio.to_thread(_fetch)


@router.get("/stats", response_model=AdminStatsResponse)
async def get_admin_stats() -> AdminStatsResponse:
    engine = get_sync_engine()

    def _fetch() -> AdminStatsResponse:
        with engine.begin() as conn:
            rag_chunks_total = int(conn.execute(select(func.count()).select_from(rag_chunks_table)).scalar() or 0)
            rag_chunks_embedded = int(
                conn.execute(
                    select(func.count()).select_from(rag_chunks_table).where(rag_chunks_table.c.embedded_at.is_not(None))
                ).scalar()
                or 0
            )
            rag_chunks_deprecated = int(
                conn.execute(
                    select(func.count()).select_from(rag_chunks_table).where(rag_chunks_table.c.deprecated_at.is_not(None))
                ).scalar()
                or 0
            )
            rag_chunks_by_partition_rows = conn.execute(
                select(rag_chunks_table.c.rag_partition, func.count().label("count"))
                .group_by(rag_chunks_table.c.rag_partition)
                .order_by(func.count().desc())
            ).all()

            vector_chunks_total = int(
                conn.execute(select(func.count()).select_from(vector_chunks_table)).scalar() or 0
            )
            vector_chunks_by_collection_rows = conn.execute(
                select(vector_chunks_table.c.collection, func.count().label("count"))
                .group_by(vector_chunks_table.c.collection)
                .order_by(func.count().desc())
            ).all()

            rag_usage_total_calls = int(conn.execute(select(func.count()).select_from(rag_usage_table)).scalar() or 0)
            rag_usage_total_tokens = int(
                conn.execute(select(func.coalesce(func.sum(rag_usage_table.c.total_tokens), 0))).scalar() or 0
            )

            usage_by_model_rows = conn.execute(
                select(
                    func.coalesce(rag_usage_table.c.model, "unknown").label("model"),
                    func.coalesce(func.sum(rag_usage_table.c.prompt_tokens), 0).label("prompt_tokens"),
                    func.coalesce(func.sum(rag_usage_table.c.completion_tokens), 0).label("completion_tokens"),
                    func.coalesce(func.sum(rag_usage_table.c.total_tokens), 0).label("total_tokens"),
                    func.count().label("call_count"),
                )
                .group_by(rag_usage_table.c.model)
                .order_by(func.coalesce(func.sum(rag_usage_table.c.total_tokens), 0).desc())
            ).all()

            usage_ts_rows = conn.execute(
                select(
                    func.date_trunc("day", rag_usage_table.c.created_at).label("day"),
                    func.coalesce(func.sum(rag_usage_table.c.prompt_tokens), 0).label("prompt_tokens"),
                    func.coalesce(func.sum(rag_usage_table.c.completion_tokens), 0).label("completion_tokens"),
                    func.coalesce(func.sum(rag_usage_table.c.total_tokens), 0).label("total_tokens"),
                )
                .group_by(func.date_trunc("day", rag_usage_table.c.created_at))
                .order_by(func.date_trunc("day", rag_usage_table.c.created_at).desc())
                .limit(30)
            ).all()

            return AdminStatsResponse(
                rag_chunks_total=rag_chunks_total,
                rag_chunks_embedded=rag_chunks_embedded,
                rag_chunks_deprecated=rag_chunks_deprecated,
                rag_chunks_by_partition=[
                    CollectionStat(name=str(name), count=int(count)) for name, count in rag_chunks_by_partition_rows
                ],
                vector_chunks_total=vector_chunks_total,
                vector_chunks_by_collection=[
                    CollectionStat(name=str(name), count=int(count)) for name, count in vector_chunks_by_collection_rows
                ],
                rag_usage_total_calls=rag_usage_total_calls,
                rag_usage_total_tokens=rag_usage_total_tokens,
                rag_usage_by_model=[
                    UsageByModel(
                        model=str(model),
                        prompt_tokens=int(prompt_tokens),
                        completion_tokens=int(completion_tokens),
                        total_tokens=int(total_tokens),
                        call_count=int(call_count),
                    )
                    for model, prompt_tokens, completion_tokens, total_tokens, call_count in usage_by_model_rows
                ],
                rag_usage_timeseries=[
                    UsageTimeseriesPoint(
                        day=day.date().isoformat() if isinstance(day, datetime) else str(day),
                        prompt_tokens=int(prompt_tokens),
                        completion_tokens=int(completion_tokens),
                        total_tokens=int(total_tokens),
                    )
                    for day, prompt_tokens, completion_tokens, total_tokens in usage_ts_rows
                ],
            )

    return await asyncio.to_thread(_fetch)


@router.post("/users/upsert", response_model=UpsertUserResponse)
async def upsert_user(request: UpsertUserRequest) -> UpsertUserResponse:
    engine = get_sync_engine()

    def _write() -> UpsertUserResponse:
        with engine.begin() as conn:
            existing = conn.execute(
                select(users_table.c.user_id, users_table.c.role).where(users_table.c.github_id == request.github_id)
            ).first()
            if existing:
                conn.execute(
                    update(users_table)
                    .where(users_table.c.github_id == request.github_id)
                    .values(
                        github_login=request.github_login,
                        email=request.email,
                        name=request.name,
                        avatar_url=request.avatar_url,
                        updated_at=func.now(),
                    )
                )
                return UpsertUserResponse(
                    user_id=str(existing.user_id),
                    github_login=request.github_login,
                    role=str(existing.role),
                )

            created = conn.execute(
                users_table.insert()
                .values(
                    github_id=request.github_id,
                    github_login=request.github_login,
                    email=request.email,
                    name=request.name,
                    avatar_url=request.avatar_url,
                )
                .returning(users_table.c.user_id, users_table.c.role)
            ).first()
            if created is None:
                raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to create user")
            return UpsertUserResponse(
                user_id=str(created.user_id),
                github_login=request.github_login,
                role=str(created.role),
            )

    return await asyncio.to_thread(_write)
