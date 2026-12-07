# syntax=docker/dockerfile:1.4
ARG BASE_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu22.04
FROM ${BASE_IMAGE}

LABEL maintainer="boredengineering"
LABEL description="3DGS (nerfstudio-project/gsplat) Blackwell CUDA 12.8 & Autonomous Agent Dev Container"

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    CUDA_HOME=/usr/local/cuda \
    PATH="/opt/venv/bin:/usr/local/cuda/bin:/root/.local/bin:${PATH}" \
    LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH}" \
    TORCH_CUDA_ARCH_LIST="12.0" \
    CUDA_ARCHITECTURES="120" \
    MAX_JOBS=8 \
    PYTORCH_NVCC="ccache /usr/local/cuda/bin/nvcc" \
    CXX="ccache g++" \
    TORCH_EXTENSION_SKIP_NVCC_GEN_DEPENDENCIES=1 \
    TORCH_DONT_CHECK_COMPILER_ABI=1 \
    CCACHE_DIR=/root/.cache/ccache \
    CCACHE_MAXSIZE=20G \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    QT_QPA_PLATFORM=offscreen \
    MPLCONFIGDIR=/tmp/matplotlib \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

# Layer 1: Core build tools, ccache 4.12.2 (with nvcc support), FFmpeg, COLMAP, headless X11/OpenGL/Vulkan, and Node.js 22 LTS
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    wget \
    gnupg \
    git \
    git-lfs \
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    unzip \
    rsync \
    jq \
    ripgrep \
    tmux \
    htop \
    nano \
    sudo \
    ffmpeg \
    imagemagick \
    colmap \
    xvfb \
    libgl1-mesa-glx \
    libgl1-mesa-dri \
    libglu1-mesa-dev \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libvulkan1 \
    vulkan-tools \
    mesa-vulkan-drivers \
    x11-xserver-utils \
    && curl -fsSL https://github.com/ccache/ccache/releases/download/v4.12.2/ccache-4.12.2-linux-x86_64.tar.xz \
        | tar xJ --strip-components=1 -C /usr/local/bin ccache-4.12.2-linux-x86_64/ccache \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# Layer 2: Isolated Python 3.11 venv via uv + pinned PyTorch 2.9.1 CUDA 12.8 (Blackwell sm_120)
# Pin torch/torchvision here BEFORE compiling any CUDA extensions so examples/requirements.txt
# never downgrades torch after building fused-ssim, fused-bilagrid, or ppisp.
RUN uv venv --python 3.11 /opt/venv && \
    /opt/venv/bin/python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))" > /etc/ld.so.conf.d/uv-python.conf && \
    ldconfig && \
    uv pip install --python /opt/venv/bin/python \
        --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.9.1 torchvision==0.24.1 && \
    uv pip install --python /opt/venv/bin/python \
        ninja \
        "setuptools<82" \
        wheel \
        jaxtyping \
        rich \
        debugpy \
        jupyter \
        ipykernel \
        "huggingface_hub[cli]"

# Layer 3: Install gsplat examples + [dev,lidar,examples] deps against pinned PyTorch 2.9.1+cu128.
# Do NOT leave a baked /opt/gsplat editable install in site-packages; postCreateCommand binds
# the live /workspaces/gsplat checkout as editable (BUILD_NO_CUDA=1 pure JIT).
COPY setup.py pyproject.toml config.yaml /tmp/gsplat-deps/
COPY gsplat/version.py /tmp/gsplat-deps/gsplat/version.py
COPY examples/requirements.txt /tmp/gsplat-deps/examples/requirements.txt

RUN printf "torch==2.9.1+cu128\ntorchvision==0.24.1+cu128\n" > /tmp/torch-constraints.txt && \
    uv pip install --python /opt/venv/bin/python \
        --no-build-isolation \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        --index-strategy unsafe-best-match \
        -c /tmp/torch-constraints.txt \
        -r /tmp/gsplat-deps/examples/requirements.txt && \
    # Override pinned fused-bilagrid (49f0ef06 lacks sm_120 fallback during GPU-less docker build)
    # with upstream commit 3bd774b6 which adds -gencode=arch=compute_120,code=sm_120.
    uv pip install --python /opt/venv/bin/python \
        --no-build-isolation --no-deps --reinstall \
        "git+https://github.com/harry7557558/fused-bilagrid@3bd774b644c3194225a5a0ddf46157092511ba3d" && \
    BUILD_NO_CUDA=1 uv pip install --python /opt/venv/bin/python \
        --no-build-isolation \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        --index-strategy unsafe-best-match \
        -c /tmp/torch-constraints.txt \
        "/tmp/gsplat-deps[dev,lidar,examples]" \
        "torch==2.9.1+cu128" "torchvision==0.24.1+cu128" && \
    uv pip uninstall --python /opt/venv/bin/python gsplat && \
    if uv pip show --python /opt/venv/bin/python opencv-python >/dev/null 2>&1; then \
        uv pip uninstall --python /opt/venv/bin/python opencv-python && \
        uv pip install --python /opt/venv/bin/python --reinstall opencv-python-headless; \
    fi && \
    rm -rf /tmp/gsplat-deps /tmp/torch-constraints.txt && \
    python -c "import torch, fused_ssim, fused_bilagrid, ppisp, pycolmap, viser, nerfview, cv2, pytest, black, cupy, nerfacc, plas; assert torch.__version__.startswith('2.9.1+cu128'), torch.__version__; print('Layer 3 ABI check passed:', torch.__version__)" && \
    for so in /opt/venv/lib/python3.11/site-packages/fused_ssim_cuda*.so /opt/venv/lib/python3.11/site-packages/fused_bilagrid_cuda*.so /opt/venv/lib/python3.11/site-packages/ppisp_cuda*.so; do \
        cuobjdump --list-elf "$so" | grep -q "sm_120" || { echo "FATAL: missing sm_120 cubin in $so" >&2; exit 1; }; \
    done && \
    echo "Layer 3 sm_120 cubin check passed"

# Layer 4: Autonomous Terminal AI Agents & MCP Servers
# Removed `|| true` on Antigravity so build fails loudly if `agy` does not install.
RUN npm install -g \
        @anthropic-ai/claude-code \
        @openai/codex \
        @modelcontextprotocol/server-filesystem \
        @executeautomation/playwright-mcp-server && \
    PW_BIN="$(npm root -g)/@executeautomation/playwright-mcp-server/node_modules/.bin/playwright" && \
    if [ -x "$PW_BIN" ]; then \
        "$PW_BIN" install --with-deps chromium; \
    else \
        npx playwright install --with-deps chromium; \
    fi && \
    curl -fsSL https://antigravity.google/cli/install.sh | bash && \
    ln -sf /root/.local/bin/agy /usr/local/bin/agy && \
    (curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash -s -- --skip-setup --skip-browser || true) && \
    rm -rf /var/lib/apt/lists/*

# Layer 5: Standard Mount Points & Vulkan ICD (aligned with devcontainer.json)
RUN mkdir -p /datasets /media/3dgs /models /eval /outputs /mnt/models_fast /tmp/matplotlib \
        /root/.cache/torch_extensions /root/.cache/torch /root/.cache/ccache /workspaces && \
    chmod -R 777 /datasets /media/3dgs /models /eval /outputs /mnt/models_fast /tmp/matplotlib /workspaces && \
    mkdir -p /etc/vulkan/icd.d && \
    echo '{"file_format_version": "1.0.0", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3"}}' > /etc/vulkan/icd.d/nvidia_icd.json

WORKDIR /workspaces
CMD ["bash"]