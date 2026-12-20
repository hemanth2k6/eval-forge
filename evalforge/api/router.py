"""Versioned API router aggregation."""

from fastapi import APIRouter

from evalforge.api.v1 import dataset_items, datasets, projects

api_v1_router = APIRouter()
api_v1_router.include_router(projects.router)
api_v1_router.include_router(datasets.router)
api_v1_router.include_router(dataset_items.router)
