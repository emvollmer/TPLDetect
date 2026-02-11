"""
--- INPUT CONFIG LOADING ---
pydantic class schemas to ensure the 'configs/....yaml' or user inputs conform
"""

from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field, field_validator, ConfigDict

from tpldetect.config.utils import (
    check_file,
    check_dir,
    check_dir_not_empty,
    find_in_dir,
)
from tpldetect.utils.helpers import get_filestem, check_pytorch_model_complete


# --- Classes per YAML config group ---
class PathsSchema(BaseModel):
    """
    Schema for path parameters.
    """

    images_dir: Path = Field(
        ..., description="Directory containing thermal image datasets"
    )
    output_dir: Path = Field(..., description="Directory for storing all results")
    network_path: Path = Field(
        ..., description="Path to DHS network blueprint (.shp & .shx)"
    )
    lod1_path: Path = Field(..., description="Path to LoD1 building model (.shp)")
    dtm_path: Path = Field(..., description="Path to DTM file (.txt / .xyz)")

    # ────────────────────────────────────────────────────────────────────
    # VALIDATORS
    # ────────────────────────────────────────────────────────────────────
    @field_validator("images_dir")
    def validate_images_dir(cls, v: Path) -> Path:
        """Ensure dataset directory exists and contains at least one folder
        which in turn contains RJPEG files."""
        check_dir_not_empty(v)
        for set_dir in v.iterdir():
            if not set_dir.is_dir():
                continue
            check_dir_not_empty(set_dir)
            if not list(set_dir.glob("*R.JPG")):
                raise FileNotFoundError(
                    f"No 'R.JPG' files found in dataset directory '{set_dir}'"
                )
        return v

    @field_validator("output_dir")
    def validate_output_dir(cls, v: Path) -> Path:
        """Ensure output directory exists or, if not, create it."""
        v.mkdir(parents=True, exist_ok=True)
        return v

    @field_validator("network_path")
    def validate_network_path(cls, v: Path) -> Path:
        """Ensure directory exists and contains .shp and .shx files."""
        check_file(v)
        if not Path(v.parent, v.stem + ".shx").is_file():
            raise FileNotFoundError(f"No .shx file found in network_path '{v}'")
        if not Path(v.parent, v.stem + ".prj").is_file():
            raise FileNotFoundError(f"No .prj file found in network_path '{v}'")
        return v

    @field_validator("lod1_path")
    def validate_build_dir(cls, v: Path) -> Path:
        """Ensure path exists and is a .shp file."""
        check_file(v)
        if not Path(v.parent, v.stem + ".shx").is_file():
            raise FileNotFoundError(f"No .shx file found in lod1_path '{v}'")
        if not Path(v.parent, v.stem + ".dbf").is_file():
            raise FileNotFoundError(f"No .dbf file found in lod1_path '{v}'")
        return v

    @field_validator("dtm_path")
    def validate_dtm_path(cls, v: Path) -> Path:
        """Ensure directory contains .txt or .xyz file."""
        check_file(v)
        return v


class AcquisitionSchema(BaseModel):
    """
    Schema for acquisition parameters.
    """

    uav: Literal["DJI_M300", "DJI_M600"] = Field(
        ..., description="UAV model used for image capture"
    )
    emissivity: bool | float | None = Field(None, description="Emissivity parameter")
    atmospheric_temp_c: bool | float | None = Field(
        None, description="Atmospheric temperature [°C] parameter"
    )
    reflected_temp_c: bool | float | None = Field(
        None, description="Reflected temperature [°C] parameter"
    )
    ir_window_temp_c: bool | float | None = Field(
        None, description="Infrared window temperature [°C] parameter"
    )
    ir_window_transmission: bool | float | None = Field(
        None, description="Infrared window transmission parameter"
    )
    relative_humidity: bool | float | None = Field(
        None, description="Relative humidity parameter"
    )


class ModelsSchema(BaseModel):
    """
    Schema for model-related parameters.
    """

    taseg_dir: Path = Field(..., description="Directory containing TASeg model")
    tufseg_dir: Path = Field(..., description="Directory containing TUFSeg model")
    infer_threshold: float = Field(..., description="Threshold for model inference")

    @field_validator("taseg_dir")
    def validate_taseg_dir(cls, v: Path) -> Path:
        """Ensure TASeg model directory exists and contains the model."""
        check_dir(v)
        check_file(Path(v, "train_config.json"))

        first_ckpt = find_in_dir(v, pattern="*.ckpt")
        first_ckpt_dir = find_in_dir(v, pattern="*.ckpt.dir")
        check_pytorch_model_complete(first_ckpt_dir)

        if get_filestem(first_ckpt) != get_filestem(first_ckpt_dir):
            raise FileNotFoundError(
                "TASeg model: '.ckpt.dir' folder to match '.ckpt' file!"
            )
        return v

    @field_validator("tufseg_dir")
    def validate_tufseg_dir(cls, v: Path) -> Path:
        """Ensure TASeg model directory exists and contains the model."""
        check_dir(v)
        check_file(Path(v, "run_config.json"))
        find_in_dir(v, pattern="*.hdf5")
        return v


class RunSchema(BaseModel):
    """
    Schema for run parameters.
    """

    n_jobs: int = Field(..., description="Number of images to process in parallel")
    log_level: Literal["WARNING", "INFO", "DEBUG"] = Field(
        ..., description="Logging level"
    )
    skip_completed_steps: bool = Field(
        ..., description="Whether to skip previously completed steps"
    )


# --- Main configuration ---
class RunConfig(BaseModel):
    """
    Overall schema for run configuration.
    """

    model_config = ConfigDict(extra="forbid")

    paths: PathsSchema
    acquisition: AcquisitionSchema
    models: ModelsSchema
    run: RunSchema
