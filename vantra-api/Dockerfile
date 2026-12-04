FROM python:3.12-slim

WORKDIR /app/vantra-api

# system deps: libpq for psqlpy
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libpq-dev fonts-dejavu-core ffmpeg && rm -rf /var/lib/apt/lists/*

COPY vantra-api/requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r requirements.txt

COPY vantra-api/app ./app
COPY vantra-api/scripts ./scripts
COPY vantra-api/docker-entrypoint.sh .
RUN python scripts/fetch_parseq.py
# Generate the sample traffic clip in /app/data/videos without local datasets.
RUN python scripts/make_traffic_video.py

# default to the compose service name for the DB
ENV VANTRA_DATABASE_URL=postgresql://vantra:vantra@db:5432/vantra

EXPOSE 8712

# wait for DB, init schema, seed on first boot (idempotent), then serve
ENTRYPOINT ["./docker-entrypoint.sh"]
