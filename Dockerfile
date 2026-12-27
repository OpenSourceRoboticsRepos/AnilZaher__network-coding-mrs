# Replication image for "Bringing Network Coding into Multi-Robot Systems" (IROS 2026). CPU only.
#
#   docker build -t ncmrs:demo .
#   docker run --rm --init ncmrs:demo                 # demo, about 1 minute
#   docker run --rm --init --user "$(id -u):$(id -g)" -v "$PWD/out:/out" ncmrs:demo \
#       python docker/replicate.py <estimator|protocols|erasures|links|fresh|overtake|deadline> --out /out
#
# .dockerignore keeps only the needed part of MH_NC/PastResults (669 MB in the repository).
FROM python:3.10-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# requirements.txt pins torch and PyYAML twice with different versions, so pip refuses it.
# torch only holds small arrays in the encoder and decoder: the CPU wheel is enough.
RUN pip install --no-cache-dir matplotlib==3.7.5 networkx==3.1 numpy==1.24.4 pandas==2.0.3 \
      PyYAML==6.0.2 scipy==1.10.1 simpy==4.1.1 typing_extensions==4.12.2 \
 && pip install --no-cache-dir torch==2.3.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu

RUN useradd -m -u 1001 demo
WORKDIR /opt/ncmrs
COPY --chown=demo:demo . .
USER demo
CMD ["python", "docker/replicate.py", "demo"]
