# DimenLab - single container, CPU only, no database. Build: docker build -t dimenlab .   Run: docker run --rm -p 10000:10000 dimenlab
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DIMENLAB_ENV=production \
    DIMENLAB_PROFILE=render \
    PORT=10000

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
# The app writes nothing to disk (uploads are processed in memory), so it runs as an unprivileged user with a read-only tree.
RUN useradd --system --uid 10001 --no-create-home appuser
USER appuser

EXPOSE 10000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/health' % os.environ.get('PORT', '10000'), timeout=4)"

CMD ["gunicorn", "--config", "gunicorn.conf.py", "wsgi:app"]
