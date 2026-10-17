# linux/amd64; original PyTorch 2.1.2, CUDA toolkit 12.1.1, cuDNN 8 devel.
FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-devel@sha256:a5de097b482f5927baf2322f4419f11044bfe4f08c7b7593dbaff8e41d03a204

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.9 \
    FORCE_CUDA=1 MAX_JOBS=2 \
    TORCH_EXTENSIONS_DIR=/opt/torch_extensions \
    HF_HOME=/workspace/catvton/cache/huggingface \
    HF_HUB_CACHE=/workspace/catvton/cache/huggingface/hub \
    HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 \
    PYTHONPATH=/opt/catvton

# OS tools only; do not install a system Python or substitute a CPU Torch.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential ca-certificates libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock manifest.json verify_lock.py /opt/catvton-runner/
RUN python -c "import sys, torch, torchvision; assert sys.version_info[:2] == (3, 10); assert torch.__version__.split('+')[0] == '2.1.2'; assert torchvision.__version__.split('+')[0] == '0.16.2'; assert torch.version.cuda == '12.1'"
RUN python -m pip install --no-cache-dir -r /opt/catvton-runner/requirements.lock

# Immutable source checkouts; no model implementation patches.
RUN git init /opt/catvton \
    && git -C /opt/catvton remote add origin https://github.com/Zheng-Chong/CatVTON.git \
    && git -C /opt/catvton fetch --depth 1 origin 999bdbe81e6008a3f5749af7c1e0b0fa3d21b48e \
    && git -C /opt/catvton checkout --detach FETCH_HEAD \
    && git init /opt/detectron2 \
    && git -C /opt/detectron2 remote add origin https://github.com/facebookresearch/detectron2.git \
    && git -C /opt/detectron2 fetch --depth 1 origin 2a420edb307c9bdf640f036d3b196bed474b8593 \
    && git -C /opt/detectron2 checkout --detach FETCH_HEAD

# CUDA compilation must work without a GPU at build time. --no-deps prevents
# DensePose's unpinned Git dependency from replacing the frozen Detectron2.
RUN python -m pip install --no-cache-dir --no-deps --no-build-isolation /opt/detectron2 \
    && python -m pip install --no-cache-dir --no-deps --no-build-isolation /opt/detectron2/projects/DensePose
RUN python /opt/catvton-runner/verify_lock.py \
    && python -c "import torch; assert torch.__version__.startswith('2.1.2'); assert torch.version.cuda == '12.1'; import detectron2._C; import densepose; from model.cloth_masker import AutoMasker; from model.pipeline import CatVTONPipeline" \
    && python -m pip freeze > /opt/catvton-runner/build-freeze.txt \
    && dpkg-query -W > /opt/catvton-runner/build-os-packages.txt

COPY run_example.py /opt/catvton-runner/run_example.py
WORKDIR /workspace/catvton
# Idle by default: starting a container must NOT download weights or spend GPU
# time on inference. Run the documented command only after execution approval.
ENTRYPOINT []
CMD ["sleep", "infinity"]
