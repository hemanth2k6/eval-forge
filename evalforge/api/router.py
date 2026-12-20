"""Versioned API router aggregation."""

from fastapi import APIRouter

from evalforge.api.v1 import (
    compare,
    dashboard,
    dataset_items,
    datasets,
    experiments,
    metrics,
    projects,
    runs,
)

api_v1_router = APIRouter()
api_v1_router.include_router(projects.router)
api_v1_router.include_router(datasets.router)
api_v1_router.include_router(dataset_items.router)
api_v1_router.include_router(experiments.router)
api_v1_router.include_router(runs.router)
api_v1_router.include_router(metrics.router)
api_v1_router.include_router(compare.router)
api_v1_router.include_router(dashboard.router)
