# GaussTwin (ICRA 2026) - headless tracking demo (rope + T-block) on the released demo data.
#
# Build (clone with submodules first: git submodule update --init --recursive --depth 1):
#   docker build -t osrr/6cyc6__gausstwin:demo .
# Data (7.1 GB, authors' Hugging Face dataset): cd dataset && bash download_demo.sh  -> <data>/demo
# Run (GPU required):
#   docker run --rm --gpus all -v <data>/demo:/data:ro -v <out>:/out osrr/6cyc6__gausstwin:demo
#   (env: DEMO_TASKS="rope rigid", DEMO_FRAMES=<n> to limit frames, DEMO_RENDER=0 to skip result.usda)
# The environment is the authors' pixi.lock (pixi 0.63.2, --frozen); the `build_repo` task is
# reproduced without its first step (Isaac Sim / Isaac Lab, used upstream only to view
# result.usda and to build the robot Gaussians).
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    TORCH_CUDA_ARCH_LIST="8.6;8.9" \
    MAX_JOBS=3 \
    CONDA_OVERRIDE_CUDA=12.4 \
    CUDA_HOME=/usr/local/cuda
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl wget git ca-certificates cmake build-essential libgl1 libegl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL -o /usr/local/bin/pixi \
        https://github.com/prefix-dev/pixi/releases/download/v0.63.2/pixi-x86_64-unknown-linux-musl \
    && chmod 755 /usr/local/bin/pixi

WORKDIR /opt/gausstwin
COPY pixi.toml pixi.lock env.sh ./
RUN pixi install --frozen && (pixi clean cache --yes || true) \
    && pixi shell-hook --frozen > /opt/pixi_activate.sh && test -s /opt/pixi_activate.sh

# segmentation weights (same URLs as checkpoints/download_ckpts.sh)
RUN mkdir -p /opt/ckpt && cd /opt/ckpt \
    && wget -q https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt \
    && wget -q https://huggingface.co/yunyangx/efficient-track-anything/resolve/main/efficienttam_s_512x512.pt

# build_repo steps 2-5 (CUDA extensions built for sm_86 / sm_89 without a GPU)
SHELL ["/bin/bash", "-c"]
RUN source /opt/pixi_activate.sh \
    && pip install torch-cluster -f https://data.pyg.org/whl/torch-2.6.0+cu124.html \
    && CXXFLAGS="$CXXFLAGS -include pthread.h" LDFLAGS="-L$CONDA_PREFIX/lib -lstdc++" \
        pip install lycon==0.2.0 --no-build-isolation \
    && pip install --no-build-isolation "git+https://github.com/nerfstudio-project/gsplat.git@v1.5.3" \
    && pip install --no-build-isolation "git+https://github.com/rahul-goel/fused-ssim/@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38"

COPY submodules/ submodules/
RUN source /opt/pixi_activate.sh \
    && pip install --no-build-isolation -e submodules/vision/segmentation/sam2 \
    && pip install --no-build-isolation -e submodules/vision/segmentation/efficient_track_anything
COPY . .
RUN source /opt/pixi_activate.sh \
    && pip install -e . \
    && pip install "numpy==1.26.4" "opencv-python==4.10.0.84" \
    && useradd -m -u 1000 demo && mkdir -p /out && chown demo /out

ENV ROOT_DIR=/opt/gausstwin GS_TWIN_DIR=/opt/gausstwin/src/gausstwin \
    FRANKA_DIR=/opt/gausstwin/src/gausstwin/assets/franka_emika/franka_description \
    CKPT_DIR=/opt/ckpt DATA_DIR=/data OUT_DIR=/out
USER demo
CMD ["bash", "-c", "source /opt/pixi_activate.sh && exec bash /opt/gausstwin/docker/run_demo.sh"]
