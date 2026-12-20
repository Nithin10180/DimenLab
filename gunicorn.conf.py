"""Gunicorn settings: ``gunicorn --config gunicorn.conf.py wsgi:app``.

One worker on purpose. DimenLab's "one heavy computation at a time" guard, its result cache and its rate limiter
live in process memory, so a second worker would double memory use and give each worker its own limits.
Threads keep cheap requests (pages, health checks, static files) responsive while a computation runs;
a second concurrent computation is answered with a friendly HTTP 503 instead of queueing.
"""
import os

bind = f"0.0.0.0:{os.environ.get('PORT', '10000')}"
workers = int(os.environ.get("DIMENLAB_WORKERS", "1"))
worker_class = "gthread"
threads = int(os.environ.get("DIMENLAB_THREADS", "4"))
timeout = 120               # longest allowed request (a t-SNE run at the profile's cap finishes far sooner)
graceful_timeout = 30
keepalive = 5
accesslog = "-"
errorlog = "-"
loglevel = os.environ.get("DIMENLAB_LOG_LEVEL", "info").lower()
