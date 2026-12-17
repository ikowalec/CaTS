from __future__ import annotations

import pytest

from reaction_hub.celery import app as celery_app


@pytest.fixture(autouse=True)
def _isolate_celery_for_tests(settings, monkeypatch):
    """Run unmocked Celery dispatches eagerly in-memory so tests never hit live Redis."""
    settings.CELERY_BROKER_URL = "memory://"
    settings.CELERY_TASK_ALWAYS_EAGER = True
    settings.CELERY_TASK_EAGER_PROPAGATES = True
    monkeypatch.setattr(celery_app.conf, "broker_url", "memory://")
    monkeypatch.setattr(celery_app.conf, "task_always_eager", True)
    monkeypatch.setattr(celery_app.conf, "task_eager_propagates", True)
