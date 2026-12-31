FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME=/opt/models
WORKDIR /srv/harmony

COPY requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt

# Download the search model now, so the first visitor doesn't wait, and fail the build if it can't run.
COPY app/memory/embeddings.py /tmp/check/
RUN cd /tmp/check && python -c "from embeddings import OnnxEmbedder; assert OnnxEmbedder().embed(['ready']).shape == (1, 384)"
ENV HF_HUB_OFFLINE=1

COPY app ./app
COPY web ./web
RUN useradd --system harmony && mkdir data && chown harmony data
USER harmony

# The image starts as a public demo. For your own use, set DEMO_MODE=false and keep it off the open internet.
ENV HOST=0.0.0.0 PORT=8000 DEMO_MODE=true
EXPOSE 8000
CMD ["python", "-m", "app", "--no-browser"]
