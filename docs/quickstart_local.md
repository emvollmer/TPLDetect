# Quickstart - Local machine

The software can also be run on your local machine. Please note that usage was only
tested on Ubuntu 22.04 with Python version `3.10`.

## Install

To install the package for direct use, set up and activate a virtual environment, then
install the repository:
```bash
python3.10 -m venv .venv
source .venv/bin/activate

# either install directly
pip install "git+https://github.com/emvollmer/TPLDetect.git"

# or clone the repository and install
git clone https://github.com/emvollmer/TPLDetect.git
cd TPLDetect
pip install .
```

Some applications are required for TPLDetect usage:

- [ExifTool](https://exiftool.org/) (version `12.4`) for temperature extraction,
- [GDAL](https://gdal.org/en/stable/download.html) (version `3.8.4`) for
  photogrammetric processing.

See the linked websites for details on how to install these applications.

Additionally, you will need access to the trained [TASeg](https://github.com/ai4os-hub/thermal-anomaly-segmenter) and [TUFSeg](https://github.com/emvollmer/TUFSeg)
AI models for the central TPLDetect analysis tasks. These can be downloaded from the
links given in the [Dockerfile](/Dockerfile#L68).

### Check installation success

To test if the installation was successful, run the following:
```bash
python -m tpldetect.cli --help
```
You should see the help message for the app appear.

## Run

The command-line interface (CLI) can be run in the terminal via the command:
```bash
python -m tpldetect.cli
```
All settings for the run are defined in the `configs/default.yaml` file.

### Overriding the default config

You can either change the parameter definitions directly in the `default.yaml`, provide a
duplicate `.yaml` with your definitions or change specific values via CLI command
directly.

To this end, the following flags can be set when running `tpldetect.cli`:
- `-c`: use a different .yaml file (**Please note:** the yaml must always contain the
  same parameters as the `default.yaml`). Example:
```bash
python -m tpldetect.cli -c /path/to/your/city.yaml
```
- `-o`: replace specific parameter definition. Example:
```bash
python -m tpldetect.cli -o paths.images_dir=/new/path/ -o run.n_jobs=2
```
For more information, use the `--help` flag.

### Debug

To debug the code, you can run from different starting points:

1. From the `cli.py` directly, which will use the default `.yaml` without additional
   parameters. This is equivalent to running: `python -m tpldetect.cli`.
2. From the `main.py` directly, where you can define a different `.yaml` or provide
   CLI parameters in the `if __name__ == "__main__"` section.

You can also set the logging level to `DEBUG` in the `default.yaml` to get a
lot more details printed to the console and your log file during a run.
