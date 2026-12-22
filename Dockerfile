# Evaluation image for the HADA optimization domains (BBOB and WFG).
FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# Optional mirrors for slow networks, e.g.
#   --build-arg DEBIAN_MIRROR=http://mirrors.tuna.tsinghua.edu.cn
#   --build-arg TORCH_INDEX_URL=https://mirrors.nju.edu.cn/pytorch/whl/cpu
#   --build-arg PIP_INDEX_URL=https://mirrors.nju.edu.cn/pypi/web/simple
ARG DEBIAN_MIRROR=""
ARG TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"
ARG PIP_INDEX_URL="https://pypi.org/simple"

# git and patch: commit and apply changes between generations
# graphviz: runtime libraries for pygraphviz (installed as a manylinux wheel)
# libgomp1: OpenMP runtime needed by the CPU torch build
RUN if [ -n "$DEBIAN_MIRROR" ]; then \
        sed -i "s|http://deb.debian.org|$DEBIAN_MIRROR|g" /etc/apt/sources.list.d/debian.sources; \
    fi \
    && apt-get -o Acquire::Retries=10 update \
    && apt-get -o Acquire::Retries=10 install -y --no-install-recommends \
        git \
        patch \
        graphviz \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /hada
RUN git config --global --add safe.directory /hada

COPY requirements.txt .

# Install the CPU wheel first to satisfy the torch requirement below.
RUN pip install --no-cache-dir torch --index-url "$TORCH_INDEX_URL"
RUN pip install --no-cache-dir --index-url "$PIP_INDEX_URL" -r requirements.txt
RUN pip install --no-cache-dir --index-url "$PIP_INDEX_URL" coco-experiment

COPY . .

RUN python -c "import cocoex, torch, litellm, networkx, pygraphviz, pandas, pymoo, docker; print('dependencies OK')"
RUN python -c "import sys; sys.path.append('metabbo'); import ec_algorithm, meta_learning; print('metabbo modules OK')"

CMD ["tail", "-f", "/dev/null"]
