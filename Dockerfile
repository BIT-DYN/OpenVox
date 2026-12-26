# OpenVox (IROS 2025): instance-level open-vocabulary probabilistic voxel mapping.
#
# Build (from the repository root):
#   docker build -t openvox:demo .
#
# Weights (about 1.6 GB) and the Replica sequences in vMAP format are not in the
# image. Fetch both from Hugging Face (public, no account), see docker/README.md:
#   python3 docker/fetch_weights.py <weights>
#   python3 docker/fetch_replica.py <data> --scenes room_0
#
# Run (needs an NVIDIA GPU; tested with 24 GB, 13.5 GB is not enough):
#   docker run --rm --gpus all --memory=24g \
#     -v <weights>:/weights:ro -v <data>:/data/dyn/object/vmap:ro -v <out>:/out \
#     openvox:demo
#
# The upstream scripts keep the authors' absolute paths. The image satisfies them
# with symbolic links, so no upstream file is changed.

FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=20
RUN apt-get -o Acquire::Retries=5 update \
 && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
      python3-dev python3-pip git ninja-build xvfb fonts-dejavu-core fonts-dejavu-extra \
      libgl1 libglib2.0-0 libgomp1 libegl1 libsm6 libxext6 libxrender1 libx11-6 \
      libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 \
      libxcb-shape0 libxcb-xinerama0 libxkbcommon-x11-0 libdbus-1-3 \
 && rm -rf /var/lib/apt/lists/*

RUN pip install pip==24.0 setuptools==69.5.1 wheel==0.43.0
RUN pip install torch==2.1.2+cu118 --index-url https://download.pytorch.org/whl/cu118
RUN pip install torchvision==0.16.2+cu118 numpy==1.26.4 --index-url https://download.pytorch.org/whl/cu118 \
      --extra-index-url https://pypi.org/simple
RUN pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1.0/index.html
RUN pip install numpy==1.26.4 mmengine==0.10.3 mmdet==3.0.0 mmyolo==0.6.0 \
      transformers==4.36.2 tokenizers==0.15.2 huggingface-hub==0.25.2 supervision==0.19.0 \
      opencv-python==4.9.0.80 opencv-python-headless==4.9.0.80 albumentations==1.4.4 \
      timm==0.6.13 lvis==0.5.3
RUN pip install numpy==1.26.4 open3d==0.18.0 scikit-image==0.22.0 scikit-learn==1.4.2 scipy==1.12.0 \
      sentence-transformers==2.7.0 spacy==3.7.4 distinctipy==1.3.4 natsort==8.4.0 \
      matplotlib==3.8.4 rich==13.7.1 sentencepiece==0.2.0 plyfile==1.0.3 pyyaml==6.0.1 \
      "click<8.2" "typer<0.10" \
 && pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl

# mmdet 3.0.0 and mmyolo 0.6.0 refuse mmcv 2.1.0, the only wheel for torch 2.1. The
# authors' OmniMap README gives the same remedy: raise the version limit.
RUN for m in mmdet mmyolo; do \
      sed -i "s/^mmcv_maximum_version = .*/mmcv_maximum_version = '2.2.0'/" \
        "$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/$m/__init__.py"; \
    done

# YOLO-World: last commit before 1f12bca, which introduced "self.text_feats, None = ...",
# a syntax error. mmyolo is only needed there for its base configuration files.
RUN git clone https://github.com/AILab-CVC/YOLO-World.git /opt/YOLO-World \
 && cd /opt/YOLO-World && git checkout -q b1b09f2f0340ca7dede69e10b7e909c469677fd9 \
 && git config submodule.third_party/mmyolo.url https://github.com/onuralpszr/mmyolo.git \
 && git submodule update --init third_party/mmyolo
ENV PYTHONPATH=/opt/YOLO-World

# TAP: its text decoder needs flash-attn. 9d31431 is the last commit before the v1.1 models, which
# changed the shape of "sem_tokens"; openvox.py expects the older shape and loads the v1.0 weights.
RUN pip install einops==0.7.0 packaging==24.0 \
 && pip install --no-deps "https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8%2Bcu118torch2.1cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
RUN git clone https://github.com/baaivision/tokenize-anything.git /opt/tokenize-anything \
 && cd /opt/tokenize-anything && git checkout -q 9d31431 \
 && pip install --no-deps --no-build-isolation .

# Build the CUDA kernel from source; the committed binaries are for other Python versions.
COPY thirdparty/tsdf-cuda /opt/tsdf-cuda
RUN cd /opt/tsdf-cuda && rm -rf build *.egg-info \
 && TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9+PTX" MAX_JOBS=2 pip install --no-build-isolation .

COPY . /opt/openvox

# The absolute paths of openvox.py, main.py and vis/vis_interaction.py
RUN mkdir -p /code1/dyn/codes/OpenWorld /data/dyn/weights /data/dyn/object/vmap \
      /home/dyn/outdoor/tokenize-anything /home/dyn/multimodal/SBERT/pretrained/model \
      /opt/openvox/openai /weights /out \
 && ln -s /opt/YOLO-World /code1/dyn/codes/OpenWorld/YOLO-World \
 && ln -s /weights /data/dyn/weights/yolo-world \
 && ln -s /weights /home/dyn/outdoor/tokenize-anything/weights \
 && ln -s /weights/all-MiniLM-L6-v2 /home/dyn/multimodal/SBERT/pretrained/model/all-MiniLM-L6-v2 \
 && ln -s /weights/clip-vit-large-patch14-336 /opt/openvox/openai/clip-vit-large-patch14-336 \
 && useradd -m -u 1000 openvox && chown openvox /out

WORKDIR /opt/openvox
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OUT_DIR=/out MPLBACKEND=Agg \
    HOME=/home/openvox OMP_NUM_THREADS=2
USER openvox
CMD ["bash", "docker/run_demo.sh"]
