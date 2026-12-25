FROM python:3.12-slim-bookworm AS core
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements-core.txt requirements-oidc.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements-oidc.txt \
    && groupadd --gid 10001 rkmmp \
    && useradd --uid 10001 --gid 10001 --no-create-home rkmmp \
    && install -d -o 10001 -g 10001 -m 0700 /var/lib/rkmmp
COPY app.py rag_app.py config.py ./
COPY .streamlit/config.toml .streamlit/config.toml
COPY src/ src/
USER 10001:10001
CMD ["python", "-m", "src.web_service", "rag", "--server.address=0.0.0.0"]

FROM core AS speech
USER root
RUN pip install --no-cache-dir torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
USER 10001:10001
CMD ["python", "-m", "src.job_worker", "--export-queue"]

FROM core AS default
