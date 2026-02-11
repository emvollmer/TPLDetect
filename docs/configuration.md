# Configuration YAML

A YAML config ([default.yaml](configs/default.yaml)) defines the following user-definable values for
TPLDetect runs:
```
paths:
  images_dir: /data/images
  output_dir: /data/outputs
  network_path: /data/resources/DHS_network.shp
  lod1_path: /data/resources/LOD1.shp
  dtm_path: /data/resources/DTM.txt
acquisition:
  uav: "DJI_M600"
  emissivity: None
  atmospheric_temp_c: None
  reflected_temp_c: None
  ir_window_temp_c: None
  ir_window_transmission: None
  relative_humidity: None
models:
  taseg_dir: /models/TASeg/
  tufseg_dir: /models/TUFSeg/
  infer_threshold: 0.1
run:
  n_jobs: 4
  log_level: INFO
  skip_completed_steps: True
```

You should be aware of what may apply to your circumstances (acquisition conditions,
computing resources, etc). This guide describes details for all the various parameters.

## Paths

The path parameters are defined as follows:

- `images_dir`: Path to where the TIR images reside
- `outputs_dir`: Path to which the outputs will be saved
- `network_path`: Path to the DHS shapefile. The directory should include a `.
shx` and `.prj` file with same name, otherwise file reading will not work.
- `lod1_path`: Path to the Level of Detail 1 building model of the surroundings around
  your DHS. The directory should include a `.dbf` file with the same name.
- `dtm_path`: Path to the Digital Terrain Model of the surroundings around your DHS.
  Filetypes that can be loaded via `np.loadtxt` are allowed, f.e. `.txt` and `.xyz`
  files.

Via correct mounting (`-v`) these default paths can work from within the Docker container.

## Acquisition

These parameters depend on acquisition conditions and are defined as follows:

- `uav`: Model of the UAV used during acquisition.

  Currently supported models are:
  1. `DJI_M600` (6 propellers)
  2. `DJI_M300` (4 propellers)

  If another model is provided, calculations default to `DJI_M600`.

> [!NOTE]
>
> For best results, choose the model that most closely matches your UAV in **size,
> mass, and propulsion**, as this affects the georeferencing calculations.

- Atmospheric and radiometric parameters:

  These parameters influence how raw thermal sensor values are converted into
  temperatures. Defining them as `None` will extract the values from the image
  metadata or, if not present, revert to the defaults (s. table below). In some cases,
  you can set parameters as `False` to revert to alternative values (s. table below)

| Parameter                      | Definition                                                                                                                                                      | Unit | Range               | Default | If `False`                 |
| ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- |---------------------|---------| -------------------------- |
| `emissivity`                   | Surface emissivity of the observed objects.                                                                                                                     | -    | 0-1                 | 0.95    | -                          |
| `atmospheric_`<br>`temp_c`     | Atmospheric air temperature along the camera-object path.                                                                                                       | °C   | ca.<br>-40°C - 60°C | 20°C    | -                          |
| `reflected_`<br>`temp_c`       | Reflected apparent temperature, accounting for thermal radiation from surroundings (e.g. sky, buildings). Often slightly lower than atmospheric T.              | °C   | ca.<br>-40°C - 60°C | 20°C    | `atmospheric`<br>`_temp_c` |
| `ir_window_`<br>`temp_c`       | Temperature of the infrared window or protective optics in front of the sensor. If camera has no distinct IR window or its temperature is unknown, leave unset. | °C   | ca.<br>-40°C - 60°C | 20°C    | `atmospheric`<br>`_temp_c` |
| `ir_window_`<br>`transmission` | Infrared transmission of the window.                                                                                                                            | -    | 0-1                 | 0.95    | 1.0                        |
| `relative_`<br>`humidity`      | Relative humidity of the air along the camera-object path.                                                                                                      | %    | 0-100               | 50      | -                          |

  > [!WARNING]
  >
  > You can set these manually according to your acquisition circumstances, but
  > be warned: **Physically illogical values will cause erroneous temperature
  > calculations and force the run to be interrupted!** When in doubt, stick to the
  > extracting directly from the image metadata or defaults by setting all to `None`.
  >
  > For a cold, winter acquisition, the manual settings might be:
  > ```
  >   emissivity: None
  >   atmospheric_temp_c: 0.0
  >   reflected_temp_c: False
  >   ir_window_temp_c: False
  >   ir_window_transmission: None
  >   relative_humidity: 75
  > ```

## Models

These parameters refer to the two implemented AI models, TASeg and TUFSeg, for thermal
anomaly detection and thermal urban feature segmentation:

- `TASeg_dir`: Path to the TASeg model (containing a `.ckpt` folder)
- `TUFSeg_dir`: Path to the TUFSeg model (containing a `.hdf5` model)
- `infer_threshold`: The inference threshold used for thresholding the predicted
  probabilities in order to generate class prediction maps.

## Run

These parameters relate to the running of the TPLDetect software and should be chosen
based on your provided hardware capabilities:

- `n_jobs`: Number of jobs to run in parallel (parallelised image processing)
- `log_level`: The logging level on what input to see in the console and log file
  ("DEBUG" for highest verbosity, "WARN" for only warnings)
- `skip_completed_steps`: Boolean to define whether previously completed steps should
  be rerun or if the processing should start where it was left off.

> [!NOTE]
>
> If any changes were made to the config / provided flags or if there is any
> discrepancy between already stored data and the current run, the run will restart
> from scratch to ensure correctness.
