FROM python:3.12-slim

ARG EXTRAS=pytorch

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HWLOC_COMPONENTS=-gl \
    MUJOCO_GL=egl \
    SDL_AUDIODRIVER=dummy \
    OMPI_ALLOW_RUN_AS_ROOT=1 \
    OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    libegl1 \
    libgl1 \
    libopenmpi-dev \
    openmpi-bin \
    swig \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY pyproject.toml setup.py readme.md LICENSE ./
COPY spinup ./spinup
COPY test ./test

RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel \
    && python -m pip install --no-cache-dir -e ".[${EXTRAS}]"

CMD ["bash"]
