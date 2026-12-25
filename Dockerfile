FROM python:3.14-slim-trixie

# Version arguments
ARG MUSCLE_VERSION=5.3
ARG HISAT2_TOKEN=oTtGWbWjaxsQ2Ho
ARG HISAT2_VERSION=2.2.1
ARG BWA_VERSION=0.7.18-1
ARG SAMTOOLS_VERSION=1.21-1
ARG KIR_GRAPH_VERSION=v2.0

# Install system dependencies
RUN apt update && apt install -y \
    wget \
    unzip \
    git \
    bwa=${BWA_VERSION} \
    samtools=${SAMTOOLS_VERSION} \
    # for pysam
    build-essential \
    zlib1g-dev \
    libbz2-dev \
    liblzma-dev \
    && apt clean \
    && rm -rf /var/lib/apt/lists/*

# Install HISAT2
RUN wget https://cloud.biohpc.swmed.edu/index.php/s/${HISAT2_TOKEN}/download -O hisat2.zip && \
    unzip hisat2.zip && \
    mv hisat2-${HISAT2_VERSION} /usr/local/hisat2 && \
    rm hisat2.zip

ENV PATH="/usr/local/hisat2:${PATH}"

# Install MUSCLE
RUN wget https://github.com/rcedgar/muscle/releases/download/v${MUSCLE_VERSION}/muscle-linux-x86.v${MUSCLE_VERSION} -O /usr/local/bin/muscle && \
    chmod +x /usr/local/bin/muscle

# Copy every package the console scripts need, and install.
#
# `graphkir` alone is not enough. pyproject declares two entry points --
# graphkir and graphkir2 -- and `[tool.setuptools.packages.find]`
# searches both "." and "src". That include list is a FILTER, not a
# requirement: if `src/` is missing from the build context,
# setuptools emits no error, silently drops it, and still writes both
# console scripts into the wheel. The commands then install onto PATH and die
# with ModuleNotFoundError on first use, which is the worst version of this
# failure because `docker build` exits 0.
COPY graphkir /app/graphkir
COPY src /app/src
COPY pyproject.toml README.md LICENSE NOTICE /app/
WORKDIR /app

# Install Python dependencies
RUN pip install --no-cache-dir .

# Fail the build, not the user's run, if a package or a data asset went
# missing. novelty_model.json is read at run time relative to its own
# __file__, so it is exactly the kind of asset that is present in a checkout
# and absent from a wheel.
# Run it from `/`, not from WORKDIR. `/app` holds the source tree and
# Python puts the working directory on sys.path, so a smoke test run
# there resolves graphkir from /app whether or not the install
# actually shipped them -- a check that could only ever pass.
RUN cd / && \
    graphkir --help > /dev/null && \
    graphkir2 --help > /dev/null && \
    python -c "import graphkir, graphkir2; \
from graphkir2.typing.novelty import NoveltyModel; NoveltyModel.load()"

# Default command so users can override with subcommands
CMD ["graphkir"]