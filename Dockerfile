FROM pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime

ENV PIP_BREAK_SYSTEM_PACKAGES=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY . /app/
WORKDIR /app
RUN pip install --upgrade pip && pip install -r requirements.txt && pip install -e .
