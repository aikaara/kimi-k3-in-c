# Kimi K3 inference engine, GPU build, for an NVIDIA A100 (sm_80) or L40S (sm_89).
#
# This image builds the CUDA backend (`make gpu`) and ships both binaries:
#   k3        the CLI
#   k3-serve  the HTTP server (Anthropic /v1/messages + OpenAI /v1/responses)
#
# It carries NO model weights: the checkpoint is 1.56 TB and the packed trunk is
# 109 GB, so they are mounted at runtime (a Modal Volume, a bind mount, or an NVMe
# volume). See deploy/README.md and deploy/modal_app.py.
#
# The CUDA runtime image is enough at run time; the devel image is only needed to
# compile, so we build in one stage and copy the binaries into a slim runtime stage.

# ---- build stage -------------------------------------------------------------------
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gcc make libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/k3
COPY . /opt/k3

# sm_80 = A100, sm_89 = L40/L40S. Override GPU_ARCH to build for one only.
ARG GPU_ARCH="-gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89"
RUN make gpu GPU_ARCH="$GPU_ARCH" && make test

# ---- runtime stage -----------------------------------------------------------------
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /opt/k3/bin/k3        /usr/local/bin/k3
COPY --from=build /opt/k3/bin/k3-serve  /usr/local/bin/k3-serve

# The checkpoint + tokenizer live here at runtime (mount a volume over it).
ENV K3_MODEL_DIR=/model \
    K3_TRUNK_DIR=/trunk \
    K3_PORT=8399 \
    K3_VRAM_GB=0 \
    OMP_NUM_THREADS=

EXPOSE 8399

# Serve on 0.0.0.0 so the container is reachable; terminate TLS at a proxy in front.
# --gpu 0 uses the first visible device; --kv latent is the long-context layout.
CMD ["/bin/sh", "-c", "exec k3-serve \"$K3_MODEL_DIR\" \
     --tok \"$K3_MODEL_DIR\" \
     ${K3_TRUNK_DIR:+--trunk \"$K3_TRUNK_DIR\"} \
     --gpu 0 --vram-gb \"$K3_VRAM_GB\" --kv latent \
     --host 0.0.0.0 --port \"$K3_PORT\" \
     ${K3_API_KEY:+--api-key \"$K3_API_KEY\"} \
     ${K3_VISION:+--vision}"]
