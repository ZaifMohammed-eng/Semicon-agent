# Running semicon-agent with Docker

The image holds the agent, Quantum ESPRESSO, LAMMPS, OpenMPI and the SSSP pseudopotentials.

## Build and run

```bash
docker build -t semicon-agent .
docker run --rm semicon-agent                       # check-tools
docker run --rm --shm-size=1g -v semicon-data:/data semicon-agent validate
docker run --rm --shm-size=1g -v semicon-data:/data semicon-agent run
```

Results stay in the `semicon-data` volume. To use your own settings, add
`-v "$PWD/site.yaml:/config/site.yaml:ro"`. Keep `workdir` under `/data`.

## REST API

```bash
cp docker/site.yaml site.yaml      # add an engineer token under api.engineers; do not commit it
docker compose up -d --build
docker compose exec semicon-agent semicon-agent -c /config/site.yaml validate   # once, before the first run
curl -X POST -H "Authorization: Bearer <token>" http://localhost:8080/runs
```

The port is open to this machine only. `GET /runs/{id}` does not ask for a token, so add
authentication and HTTPS in front of the API before other people can reach it.

## Publish

```bash
git tag v0.1.0 && git push origin v0.1.0
```

GitHub Actions builds the image, runs the ZrO2/HfO2 validation, and publishes to
`ghcr.io/zaifmohammed-eng/semicon-agent` only if it passes.

## Clusters

The image runs calculations locally inside the container; `sbatch` is not included. On a Slurm
cluster, use the conda install with `compute.backend: slurm`.
