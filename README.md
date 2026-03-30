<h1 align="center">
<img src="docs/assets/TPLDetect_logo.png" width="400">
</h1>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.19266091">
    <img src="https://zenodo.org/badge/DOI/10.5281/zenodo.19266091.svg" alt="DOI">
  </a>
  <a href="./LICENSE.md">
    <img src="https://img.shields.io/badge/License-BSD%203--Clause-blue.svg" alt="License: BSD 3-Clause">
  </a>
  <a href="https://www.python.org/downloads/release/python-3100/">
    <img src="https://img.shields.io/badge/Python-3.10-blue.svg" alt="Python 3.10">
  </a>
</p>

The Thermography-based Pipeline Leak Detection (TPLDetect) software provides the
means for detecting leaks in district heating system (DHS) pipelines through automatic
thermal image analysis. To this end, it utilises the [TASeg](https://github.com/ai4os-hub/thermal-anomaly-segmenter) and [TUFSeg](https://github.com/emvollmer/TUFSeg) AI models. With provided inputs of UAS-based thermal image datasets, a map of colour-coded potential leak locations is returned.

<div align="center">
    <img src="docs/assets/output_map.png" width="800px">
</div>

## Prerequisites

### Data

To use the package, you will need to have the following data at hand:
- Thermal `R.JPEG` images (i.e. acquired by a FLIR camera),
- DHS pipeline locations,
- LOD1 building model and digital terrain model around your DHS's location.

A typical layout may look like:
```
images/       --> Thermal R.JPEG images
  01/           ---> Dataset #1
    ...R.JPG
  02/           ---> Dataset #2
    ...R.JPG
resources/    --> Resources for the DHS
  DHS_network.shp (+ .shx + .prj ...)
  LOD1.shp        (+ .shx + .dbf ...)
  DTM.txt/.xyz
outputs/      --> Output storage (will be created)
```

### Run configuration

A YAML config defines some user-definable values for software runs. For details on
what these encompass and how to define them, see the
[configuration](docs/configuration.md) guide.


## Installation and usage

Installation and package usage can occur via Docker or directly on your local
machine. Local machine usage was only tested on Ubuntu 22.04 with Python version `3.10`,
which is why Docker is recommended. The following guides include further details:

- [Quickstart - Docker](/docs/quickstart_docker.md)
- [Quickstart - Local machine](/docs/quickstart_local.md)


## Project structure

```
TPLDetect/
│
├── pyproject.toml              ---> package setup
├── requirements.txt            ---> package dependencies
├── requirements_docker.txt     ---> package dependencies for Docker install
├── README.md                   ---> this file
├── LICENSE                     ---> license
├── VERSION                     ---> version
├── Dockerfile                  ---> file for Docker image build
│
├── configs/                    ---> user-defined configuration
│   └── default.yaml
│
├── models/                     ---> AI models storage
│   ├── TASeg                       --> folder for Thermal Anomaly Segmenter (TASeg)
│   └── TUFSeg                      --> folder for Thermal Urban Feature Segmenter (TUFSeg)
│
├── data/                       ---> required input storage
│   ├── images                      --> folder for thermal image datasets
│   └── resources                   --> folder for DHS shapes, LoD1 building model and DTM
│
└── tpldetect/                  ---> package
    ├── __init__.py
    ├── cli.py                      --> command-line interface entrypoint
    ├── main.py                     --> main coordination
    ├── dataset.py                  --> dataset creation
    ├── engine.py                   --> parallelisation engine
    │
    ├── config/                 ---> user input reading and checking
    │   ├── __init__.py
    │   ├── schema.py
    │   ├── loader.py
    │   ├── logger.py
    │   └── utils.py
    │
    ├── preprocess/             ---> dataset preprocessing
    │   ├── __init__.py
    │   ├── steps/                  ---> preprocessing steps
    │   │   ├── filter.py
    │   │   ├── georeference.py
    │   │   ├── mask.py
    │   │   └── temperature_calcs.py
    │   ├── utils/                  ---> preprocessing utilities
    │   │   ├── composite_SD.py
    │   │   ├── FLIRdata.py
    │   │   ├── metadata.py
    │   │   ├── shapedata.py
    │   │   └── thermaldata.py
    │   ├── dataset_taseg.py        ---> TASeg input preprocessing
    │   └── dataset_tufseg.py       ---> TUFSeg input preprocessing
    │
    ├── models/                 ---> AI model wrappers / functions
    │   ├── __init__.py
    │   ├── utils/
    │   │   └── inference.py
    │   ├── taseg.py
    │   └── tufseg.py
    │
    ├── postproc/               ---> dataset postprocessing
    │   ├── __init__.py
    │   ├── steps/                  ---> postprocessing steps
    │   │   ├── categorisation.py
    │   │   ├── extract_regions.py
    │   │   ├── filter_size.py
    │   │   ├── filter_temperature.py
    │   │   ├── localise.py
    │   │   ├── map_creation.py
    │   │   └── merge_duplicates.py
    │   ├── processor.py            ---> TASeg & TUFSeg combined output postprocessing
    │   └── utils.py                ---> postprocessing utilities
    │
    └── utils/                  ---> globally shared utilities
        ├── __init__.py
        ├── constants.py
        ├── helpers.py
        └── plotting.py
```

## License

This project is released under the [BSD-3-Clause license](LICENSE).

## Citation

If you use this software, please cite:

Vollmer, E. (2026). *TPLDetect: Thermography-based Pipeline Leak Detection* (v1.0-dissertation). Zenodo. [https://doi.org/10.5281/zenodo.19266091](https://doi.org/10.5281/zenodo.19266091)

For methodological details, please also cite the accompanying dissertation:

Vollmer, E. (2026). *Towards Automatic Thermography-Based Leak Detection in District Heating Systems* (Doctoral dissertation, Karlsruhe Institute of Technology). [https://doi.org/10.5445/IR/1000191747](https://doi.org/10.5445/IR/1000191747)

## References

TPLDetect is a culmination of content and code from the following publications:

- Vollmer et al. (2023). *Automatic analysis of UAS-based thermal images to detect leakages in district heating systems*. [https://doi.org/10.1080/01431161.2023.2242586](https://doi.org/10.1080/01431161.2023.2242586)
- Vollmer et al. (2024). *Detecting district heating leaks in thermal imagery: Comparison of anomaly detection methods*. [https://doi.org/10.1016/j.autcon.2024.105709](https://doi.org/10.1016/j.autcon.2024.105709)
- Vollmer et al. (2025). *Leak detection using thermal imagery: Deep learning versus traditional computer vision state-of-the-art*. [https://doi.org/10.1016/j.isprsjprs.2025.06.006](https://doi.org/10.1016/j.isprsjprs.2025.06.006)
- Vollmer et al. (2025). *Enhancing UAS-Based Multispectral Semantic Segmentation Through Feature Engineering*. [https://doi.org/10.1109/JSTARS.2025.3537330](https://doi.org/10.1109/JSTARS.2025.3537330)

## Acknowledgments

Special thanks to Marinus Vogl and Air Bavarian GmbH for their support with equipment and services during the UAS-based image acquisition. Additional thanks go to all who helped annotate the images to create the [TASeg](https://doi.org/10.5281/zenodo.14287864) and [TUFSeg](https://doi.org/10.5281/zenodo.10814412) semantic segmentation datasets for model training.

The TPLDetect codebase builds directly upon the [TASeg](https://github.com/ai4os-hub/thermal-anomaly-segmenter) and [TUFSeg](https://github.com/emvollmer/TUFSeg) repositories. All who contributed to these projects are gratefully acknowledged. Additionally, this repository makes use of [several libraries](requirements.txt) and other open source projects to perform various tasks. Among these are:

- [cv2](https://github.com/opencv/opencv)
- [flirimageextractor](https://github.com/nationaldronesau/FlirImageExtractor)
- [gdal](https://github.com/OSGeo/gdal)
- [scikit-image](https://github.com/scikit-image/scikit-image)
- [segmentation-models](https://github.com/qubvel/segmentation_models)
- [transformers](https://github.com/huggingface/transformers)
