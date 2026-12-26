FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    OPENBLAS_NUM_THREADS=4 \
    OMP_NUM_THREADS=4

WORKDIR /opt/probabilistic-barrier

COPY requirements.txt /opt/probabilistic-barrier/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /opt/probabilistic-barrier/requirements.txt

COPY . /opt/probabilistic-barrier/

ENTRYPOINT ["python", "src/run_all.py"]
