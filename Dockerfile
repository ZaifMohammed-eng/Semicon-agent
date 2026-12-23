# semicon-agent with Quantum ESPRESSO, LAMMPS, OpenMPI and SSSP pseudopotentials
FROM condaforge/miniforge3:26.1.1-3

# SSSP efficiency files go to /usr/share/espresso/pseudo, the path the default config uses
RUN apt-get update \
 && apt-get install -y --no-install-recommends quantum-espresso-data-sssp \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY environment.yml ./
RUN mamba env create -y -f environment.yml && mamba clean -afy
ENV PATH=/opt/conda/envs/semicon/bin:$PATH \
    OMP_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY semicon_agent ./semicon_agent
RUN python -m pip install --no-cache-dir ".[api,mcp]"
COPY docker/site.yaml /config/site.yaml

# mpirun refuses to run as root, so use a normal user; results live in /data
RUN useradd --create-home --uid 10001 agent && mkdir -p /data && chown agent:agent /data
USER agent
WORKDIR /data
VOLUME /data
EXPOSE 8080

ENTRYPOINT ["semicon-agent", "-c", "/config/site.yaml"]
CMD ["check-tools"]
