ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.10-py3
FROM ${BASE_IMAGE}

RUN apt update && apt install -y --no-install-recommends \
    llvm lldb llvm-dev llvm-runtime \
    libaio-dev &&\
    rm -rf /var/lib/apt/lists/*

# ROCDXG — the user-mode bridge that lets the ROCr runtime reach the GPU through
# DXCore (/dev/dxg) instead of /dev/kfd. Required for ROCm under WSL2, where no
# amdgpu kernel driver exists. Self-contained: nothing needs to be installed in
# the WSL distro, only libdxcore.so bind-mounted in at run time (see launch.sh).
# Build with --build-arg ROCDXG_VERSION=1.2.1; empty means "not a WSL build".
ARG ROCDXG_VERSION=""
RUN if [ -n "$ROCDXG_VERSION" ]; then \
        curl -fsSL -o /tmp/rocdxg.deb \
            "https://github.com/ROCm/librocdxg/releases/download/v${ROCDXG_VERSION}/rocdxg-roct_${ROCDXG_VERSION}_amd64.deb" && \
        dpkg -i /tmp/rocdxg.deb && \
        ldconfig && \
        rm /tmp/rocdxg.deb ; \
    fi

ADD ./requirements.txt /tmp/requirements.txt
ADD ./requirements-dev.txt /tmp/requirements-dev.txt
RUN pip install -r /tmp/requirements.txt -r /tmp/requirements-dev.txt &&\
    rm /tmp/requirements.txt /tmp/requirements-dev.txt

# Install the optional paged decode backend in CUDA images and pin the base image's PyTorch.
COPY pyproject.toml /tmp/ironcore-pyproject.toml
RUN ironcore_cuda="$(python3 -c 'import torch; print(torch.version.cuda or "")')" && \
    if [ -n "$ironcore_cuda" ]; then \
        python3 -c 'from importlib.metadata import version; print("torch==" + version("torch"))' \
            > /tmp/ironcore-torch-constraint.txt && \
        python3 -c 'import tomllib; project = tomllib.load(open("/tmp/ironcore-pyproject.toml", "rb"))["project"]; print(*project["optional-dependencies"]["tilelang"], sep="\n")' \
            > /tmp/ironcore-tilelang-requirements.txt && \
        python3 -m pip install -c /tmp/ironcore-torch-constraint.txt \
            -r /tmp/ironcore-tilelang-requirements.txt && \
        python3 -c 'import tilelang' && \
        rm /tmp/ironcore-torch-constraint.txt /tmp/ironcore-tilelang-requirements.txt; \
    fi && \
    rm /tmp/ironcore-pyproject.toml

# Make the runtime-mounted workspace (/workspace) importable without PYTHONPATH.
# The source is mounted at runtime; ./ironcore-run handles CLI dispatch.
RUN python3 -c "import site; open(site.getsitepackages()[0]+'/ironcore-dev.pth','w').write('/workspace\n')"
