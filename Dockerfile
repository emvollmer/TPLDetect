FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04 AS builder
ENV DEBIAN_FRONTEND=noninteractive
ARG PYTHON=python3

# 1) Install only what's required to build wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3-pip software-properties-common \
    git \
    wget ca-certificates \
    exiftool \
    libgl1 libglib2.0-0 \
    && add-apt-repository ppa:ubuntugis/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    gdal-bin \
    libgdal-dev \
    && rm -rf /var/lib/apt/lists/*

ENV CPLUS_INCLUDE_PATH=/usr/include/gdal
ENV C_INCLUDE_PATH=/usr/include/gdal

WORKDIR /w

# Copy only packaging metadata first for caching
COPY pyproject.toml /w/
COPY requirements.txt /w/
COPY VERSION /w/
COPY README.md /w/
# if referenced by pyproject readme (optional but safe)

COPY tpldetect /w/tpldetect

RUN pip install --no-cache-dir -U pip setuptools wheel && \
    pip install --no-cache-dir .

# -------------------------

FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04 AS runtime
ENV DEBIAN_FRONTEND=noninteractive

# 2) Runtime libs only (no -dev)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3-pip software-properties-common \
    wget ca-certificates \
    exiftool \
    libgl1 libglib2.0-0 \
    && add-apt-repository ppa:ubuntugis/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    nano \
    gdal-bin \
    libgdal30 \
    && rm -rf /var/lib/apt/lists/*

# 3) Copy python packages from builder
COPY --from=builder /usr/local/lib/python3.10/dist-packages /usr/local/lib/python3.10/dist-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# setup directory
ENV ROOT_DIR=/srv/TPLDetect
ENV MODEL_PATH=${ROOT_DIR}/models
WORKDIR ${ROOT_DIR}

RUN mkdir -p ${MODEL_PATH}/TASeg/base_segformer \
    ${MODEL_PATH}/TASeg/checkpoints/fine_tune \
    ${MODEL_PATH}/TASeg/checkpoints/fine_tune/epoch=21-step=484.ckpt.dir \
    ${MODEL_PATH}/TUFSeg

# download models
RUN wget -O ${MODEL_PATH}/TASeg/checkpoints/fine_tune/epoch=21-step=484.ckpt \
    'https://share.cloud.ai4eosc.eu/index.php/s/DYi8oZydHm9Q8od/download' && \
    wget -O ${MODEL_PATH}/TASeg/checkpoints/fine_tune/epoch=21-step=484.ckpt.dir/config.json \
    'https://share.cloud.ai4eosc.eu/index.php/s/oWWiDK4gJ2p764T/download' && \
    wget -O ${MODEL_PATH}/TASeg/checkpoints/fine_tune/epoch=21-step=484.ckpt.dir/pytorch_model.bin \
    'https://share.cloud.ai4eosc.eu/index.php/s/Wkf95E4wqzZ4adz/download' && \
    wget -O ${MODEL_PATH}/TASeg/train_config.json \
    'https://share.cloud.ai4eosc.eu/index.php/s/YYwNT6y7kWFir3B/download' && \
    wget -O ${MODEL_PATH}/TASeg/base_segformer/config.json \
    'https://share.cloud.ai4eosc.eu/index.php/s/GEpZeXNxeJCrko2/download' && \
    wget -O ${MODEL_PATH}/TASeg/base_segformer/pytorch_model.bin \
    'https://share.cloud.ai4eosc.eu/index.php/s/yFTQte5ADRxGWoA/download'

RUN wget -O ${MODEL_PATH}/TUFSeg/UNet.hdf5 \
    'https://share.cloud.ai4eosc.eu/index.php/s/zKspnjCmiiSbwHW/download' && \
    wget -O ${MODEL_PATH}/TUFSeg/run_config.json \
    'https://share.cloud.ai4eosc.eu/index.php/s/f2tSmAwb9ZKq94x/download' && \
    wget -O ${MODEL_PATH}/TUFSeg/eval.json \
    'https://share.cloud.ai4eosc.eu/index.php/s/JrxMxarMfMqB2w7/download'

# copy directory
COPY . ${ROOT_DIR}

# enter in the cli app (s. toml)
ENTRYPOINT ["tpldetect"]
