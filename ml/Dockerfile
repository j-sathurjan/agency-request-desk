# One file, two images: "training" also runs the evaluation step, "serving" runs the endpoint.
FROM python:3.13-slim AS base
WORKDIR /opt/program
COPY requirements.txt .
RUN pip install --no-cache-dir --disable-pip-version-check -r requirements.txt
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

FROM base AS training
COPY dataset.py train.py evaluate.py ./
ENTRYPOINT ["python", "/opt/program/train.py"]

FROM base AS serving
COPY serve.py ./
EXPOSE 8080
ENTRYPOINT ["python", "/opt/program/serve.py"]
