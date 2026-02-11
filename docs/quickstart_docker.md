# Quickstart - Docker

This package is configured to enable software runs in Docker containers. The following
guide describes how this can be done.

## Docker introduction

Docker is the easiest way to run this package on any OS without worrying about Python
versions or dependency conflicts. If you're new to Docker, here are some helpful sources:

* **New to Docker?** Check out this [Beginner's Guide](https://medium.com/@iamqitmeeer/a-straightforward-docker-guide-for-beginners-6e96cd6de529) for a 5-minute overview.
* **Need to install it?** Download [Docker Desktop](https://www.docker.com/products/docker-desktop/) for your OS.

## Image building

### Build the image locally

To build the image from the repository root, clone it from GitHub, then build using
the docker command:
```bash
git clone https://github.com/emvollmer/TPLDetect.git
cd TPLDetect
docker build --progress=plain -t tpldetect .
```
Building takes around 10 min with a stable internet connection.

### Check build success

To test if the build was successful, run the following:
```bash
docker run --rm tpldetect --help
```
You should see the help message for the `tpldetect.cli` app appear.

To look around inside, you can create a sample container:
```bash
docker run --rm -it --entrypoint /bin/bash tpldetect
```
Overwriting the entrypoint as `/bin/bash` replaces the automatic software run.

## Run

To run the software in a container, use the following command with the
`/local/path/to/your/...` paths adapted to your setup:
```bash
docker run --rm -it
  -v "/local/path/to/your/images:/srv/TPLDetect/data/images"
  -v "/local/path/to/your/resources:/srv/TPLDetect/data/resources"
  -v "/local/path/to/your/outputs:/srv/TPLDetect/data/outputs"
  tpldetect
```
The `-v` flags mount the required source and destination paths. If everything is in
the same `data` folder locally, i.e. `data/images`, `data/resources`, and
`data/outputs` you can simplify with:
```bash
docker run --rm -it
  -v "/local/path/to/your/data:/srv/TPLDetect/data"
  tpldetect
```

### Overriding the default config

You can override config values (see [default.yaml](configs/default.yaml)) directly via
the CLI:
```bash
docker run --rm -it
  -v "/local/path/to/your/data:/srv/TPLDetect/data"
  tpldetect
    -o run.skip_completed_steps=false
```
Alternatively, you can provide an adapted `.yaml` file via:
```bash
docker run --rm -it
  -v "/local/path/to/your/data:/srv/TPLDetect/data"
  -v "/local/path/to/your/custom.yaml:/srv/TPLDetect/configs/custom.yaml"
  tpldetect
    -c /srv/TPLDetect/configs/custom.yaml
```
