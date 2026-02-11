"""
--- UTILS ---
Functions / classes to calculate temperature arrays from TIR (RJPEG) images

----- Credit -----
Copyright (C) gtatter, Nervengift, Nationaldronesau
Copyright (C) 2022 Elena Vollmer

This script is vastly based on Nationaldronesau's flirimageextractor.py,
who based it off of Nervengift's flir_image_extractor.py script. Both
additionally credit gtatter's raw value to
temperature conversion (R package).
- Nationaldronesau: https://github.com/nationaldronesau/FlirImageExtractor (MIT)
- Nervengift: https://github.com/Nervengift/read_thermal.py (CC0)
- gtatter: https://github.com/gtatters/Thermimage/blob/master/R/raw2temp.R

----- Adaptations -----
1) functions were added to be able to adapt recorded metadata in case
temperature, emissivity, etc. weren't correctly specified by the camera. This
includes the functions "adapt_meta_to_user_data" and "redefine_meta_value".
2) account for very negative values in calculation which can lead to an error
in the logarithmic function.
3) a way to save the results to a user specific directory.
4) using logging from a different function
"""

import io
import json
import os
import re
import subprocess
from math import sqrt, exp
from pathlib import Path
import logging

import numpy as np
from tpldetect.config.logger import color

logging.getLogger("PIL.TiffImagePlugin").setLevel(logging.WARNING)
from PIL import Image, ImageEnhance  # noqa: E402

logging.getLogger("matplotlib").setLevel(logging.WARNING)
from matplotlib import pyplot as plt, cm  # noqa: E402

logger = logging.getLogger(__name__)


class FlirImageExtractor:
    """
    Instance of FlirImageExtractor
    """

    def __init__(
        self,
        user_flir_params: dict,  # user params from cfg.acquisition
        exiftool_path: str = "exiftool",
        is_debug: bool = False,
        palettes=None,
    ):
        if palettes is None:
            palettes = [cm.bwr, cm.gnuplot2, cm.gist_ncar]
        self.exiftool_path = exiftool_path
        self.is_debug = is_debug
        self.flir_img_filename = None
        self.flir_img_bytes = None
        self.default_distance = 1.0
        self.rgb_image_np = None
        self.tir_image_np = None
        self.palettes = palettes

        # valid for PNG thermal images
        self.fix_endian = True
        self.use_thumbnail = False

        self.meta = None
        # get user-defined flir parameters for optional
        self.user_flir_params = user_flir_params
        logger.info(
            "Using the following user-defined FLIR parameters:\n"
            + color(json.dumps(self.user_flir_params, indent=2), c="gy")
        )

    def loadfile(self, file):
        """
        Loads an image file from a file path or a file-like object

        :param file: File path or file like object to load the image from
        :return:
        """
        if not isinstance(file, io.IOBase):
            if not os.path.isfile(file):
                raise ValueError(
                    "Input file does not exist or this user don't have "
                    "permission on this file"
                )
            if self.is_debug:
                logger.debug("Flir image filepath:{}".format(file))

            self.flir_img_filename = file
        else:
            if self.is_debug:
                logger.debug("Loaded file from object")
            self.flir_img_bytes = file

    def get_metadata(self, flir_img_file):
        """
        Given a valid file path or file-like object get relevant metadata out of
        the image using exiftool.

        :param flir_img_file: File path or file like object to load the image
        from
        :return:
        """
        self.loadfile(flir_img_file)

        if self.flir_img_filename:
            meta_json = subprocess.check_output(
                [self.exiftool_path, "-q", "-q", self.flir_img_filename, "-j"]
            )
        else:
            args = ["exiftool", "-q", "-q", "-j", "-"]
            p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            meta_json, err = p.communicate(input=self.flir_img_bytes.read())

        return json.loads(meta_json.decode())[0]

    def check_for_thermal_image(self, flir_img_file):
        """
        Given a valid image path, return a boolean of whether the image contains
        thermal data.

        :param flir_img_file: File path or file like object to load the
         image from
        :return: Bool
        """
        metadata = self.get_metadata(flir_img_file)
        return "RawThermalImageType" in metadata

    def process_image(self, flir_img_file, RGB=False):
        """
        Given a valid image path, process the file: extract real thermal values
        and an RGB image if specified. Option to overwrite FLIR metadata
        parameters regarding image acquisition conditions in case they were
        incorrectly saved by camera.

        :param flir_img_file: File path or file like object to load the image
        from
        :param RGB: (Optional) Boolean for whether to extract the embedded RGB
        :return:
        """
        if not self.check_for_thermal_image(flir_img_file):
            raise ValueError(f"Image '{flir_img_file}' does not contain thermal data!")

        # # if bytesIO then save the image file to the class variable
        # self.loadfile(flir_img_file)

        # if it's a TIFF different settings are required
        if self.get_image_type().upper().strip() == "TIFF":
            # valid for tiff images from Zenmuse XTR
            self.use_thumbnail = True
            self.fix_endian = False

        # extract the thermal image and set it to the class variable
        self.tir_image_np = self.extract_thermal_image()

        if RGB:
            self.rgb_image_np = self.extract_embedded_image()

    def get_image_type(self):
        """
        Get the embedded thermal image type, generally can be TIFF or PNG

        :return:
        """
        if self.flir_img_filename:
            meta_json = subprocess.check_output(
                [
                    self.exiftool_path,
                    "-RawThermalImageType",
                    "-j",
                    self.flir_img_filename,
                ]
            )
        else:
            self.flir_img_bytes.seek(0)
            args = ["exiftool", "-RawThermalImageType", "-j", "-"]
            p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            meta_json, err = p.communicate(input=self.flir_img_bytes.read())

        return json.loads(meta_json.decode())[0]["RawThermalImageType"]

    def get_rgb_np(self):
        """
        Return the last extracted rgb image

        :return:
        """
        return self.rgb_image_np

    def get_thermal_np(self):
        """
        Return the last extracted thermal image

        :return:
        """
        return self.tir_image_np

    def extract_embedded_image(self):
        """
        extracts the visual image as 2D numpy array of RGB values

        :return: Numpy Array of RGB values
        """
        image_tag = "-EmbeddedImage"

        if self.flir_img_filename:  # causes the warning without -m
            visual_img_bytes = subprocess.check_output(
                [self.exiftool_path, "-m", image_tag, "-b", self.flir_img_filename]
            )
        else:
            self.flir_img_bytes.seek(0)
            args = ["exiftool", "-m", image_tag, "-b", "-"]
            p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            visual_img_bytes, err = p.communicate(input=self.flir_img_bytes.read())

        visual_img_stream = io.BytesIO(visual_img_bytes)
        visual_img_stream.seek(0)

        visual_img = Image.open(visual_img_stream)
        visual_np = np.array(visual_img)

        return visual_np

    def adapt_meta_to_user_data(self):
        """
        Adapt image meta dictionary (extracted from json from image) to reflect
        user given inputs and bring into same format (float/int/str) as original
        """
        # change emissivity
        self.redefine_meta_value("Emissivity", self.user_flir_params["emissivity"])
        self.redefine_meta_value(
            "IRWindowTransmission",
            self.user_flir_params["ir_window_transmission"],
            alt_val=1.0,
        )

        # change temperatures
        self.redefine_meta_value(
            "AtmosphericTemperature",
            self.user_flir_params["atmospheric_temp_c"],
            add_str="C",
        )
        self.redefine_meta_value(
            "ReflectedApparentTemperature",
            self.user_flir_params["reflected_temp_c"],
            alt_val=self.user_flir_params["atmospheric_temp_c"],
            add_str="C",
        )
        self.redefine_meta_value(
            "IRWindowTemperature",
            self.user_flir_params["ir_window_temp_c"],
            alt_val=self.user_flir_params["atmospheric_temp_c"],
            add_str="C",
        )

        # change humidity
        self.redefine_meta_value(
            "RelativeHumidity", self.user_flir_params["relative_humidity"], add_str="%"
        )

    def redefine_meta_value(self, key, val, alt_val=None, add_str=None):
        """
        Define or redefine image meta dictionary value given the associated key.

        :param key: (Str) name of dict key
        :param val: (Float/Int) new value to be saved to the provided key
        :param alt_val: (Float/Int) (Optional) alternative value to be saved to
        provided key in case val is False
        :param add_str: (Str) (Optional) additional string to append to val
        before saving to keep formatting to original
        """
        if val is False:
            val = alt_val

        if val is not None:
            if add_str is not None:
                self.meta[key] = str(val) + " " + add_str
            else:
                self.meta[key] = val

    def extract_thermal_image(self):
        """
        extracts the thermal image as 2D numpy array with temperatures in oC

        :return: Numpy Array of thermal values
        """

        # read image metadata needed for conversion of the raw sensor values
        # E=1,SD=1,RTemp=20,ATemp=RTemp,IRWTemp=RTemp,IRT=1,RH=50,PR1=21106.77,
        # PB=1501,PF=1,PO=-7340,PR2=0.012545258
        # use relative ua_height instead of subject distance here
        if self.flir_img_filename:
            meta_json = subprocess.check_output(
                [
                    self.exiftool_path,
                    self.flir_img_filename,
                    "-Emissivity",
                    "-RelativeAltitude",
                    "-AtmosphericTemperature",
                    "-ReflectedApparentTemperature",
                    "-IRWindowTemperature",
                    "-IRWindowTransmission",
                    "-RelativeHumidity",
                    "-PlanckR1",
                    "-PlanckB",
                    "-PlanckF",
                    "-PlanckO",
                    "-PlanckR2",
                    "-j",
                ]
            )
        else:
            self.flir_img_bytes.seek(0)
            args = [
                "exiftool",
                "-Emissivity",
                "-RelativeAltitude",
                "-AtmosphericTemperature",
                "-ReflectedApparentTemperature",
                "-IRWindowTemperature",
                "-IRWindowTransmission",
                "-RelativeHumidity",
                "-PlanckR1",
                "-PlanckB",
                "-PlanckF",
                "-PlanckO",
                "-PlanckR2",
                "-j",
                "-",
            ]
            p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            meta_json, err = p.communicate(input=self.flir_img_bytes.read())

        self.meta = json.loads(meta_json.decode())[0]

        # use exiftool to extract the TIRs (causes the warning without -m)
        if self.flir_img_filename:
            thermal_img_bytes = subprocess.check_output(
                [
                    self.exiftool_path,
                    "-m",
                    "-RawThermalImage",
                    "-b",
                    self.flir_img_filename,
                ]
            )
        else:
            self.flir_img_bytes.seek(0)
            args = ["exiftool", "-m", "-RawThermalImage", "-b", "-"]
            p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            thermal_img_bytes, err = p.communicate(input=self.flir_img_bytes.read())

        thermal_img_stream = io.BytesIO(thermal_img_bytes)
        thermal_img_stream.seek(0)

        thermal_img = Image.open(thermal_img_stream)
        thermal_np = np.array(thermal_img)

        # adapt metadata to reflect user inserted data if provided
        if any(self.user_flir_params):
            self.adapt_meta_to_user_data()

        # raw values -> temperature
        if "RelativeAltitude" in self.meta:
            self.meta["SubjectDistance"] = FlirImageExtractor.extract_float(
                self.meta["RelativeAltitude"]
            )
        elif "SubjectDistance" in self.meta:
            self.meta["SubjectDistance"] = FlirImageExtractor.extract_float(
                self.meta["SubjectDistance"]
            )
        else:
            self.meta["SubjectDistance"] = self.default_distance

        if self.fix_endian:
            # fix endianness, the bytes in embedded png are in the wrong order
            thermal_np = np.right_shift(thermal_np, 8) + np.left_shift(
                np.bitwise_and(thermal_np, 0x00FF), 8
            )

        logger.debug(f"Meta for conversion set as:\n{json.dumps(self.meta, indent=2)}")

        # run the thermal data numpy array through the raw2temp conversion
        return self.raw2temp(
            thermal_np,
            E=self.meta["Emissivity"],
            OD=self.meta["SubjectDistance"],
            RTemp=FlirImageExtractor.extract_float(
                self.meta["ReflectedApparentTemperature"]
            ),
            ATemp=FlirImageExtractor.extract_float(self.meta["AtmosphericTemperature"]),
            IRWTemp=FlirImageExtractor.extract_float(self.meta["IRWindowTemperature"]),
            IRT=self.meta["IRWindowTransmission"],
            RH=int(FlirImageExtractor.extract_float(self.meta["RelativeHumidity"])),
            PR1=self.meta["PlanckR1"],
            PB=self.meta["PlanckB"],
            PF=self.meta["PlanckF"],
            PO=self.meta["PlanckO"],
            PR2=self.meta["PlanckR2"],
        )

    # @staticmethod
    def raw2temp(
        self,
        raw,
        E=0.95,
        OD=1.0,
        RTemp=20.0,
        ATemp=20.0,
        IRWTemp=20.0,
        IRT=0.95,
        RH=50,
        PR1=21106.77,
        PB=1501,
        PF=1,
        PO=-7340,
        PR2=0.012545258,
    ):
        """
        convert raw values from the flir sensor to temperatures in C
        # this calculation has been ported to python from
        # https://github.com/gtatters/Thermimage/blob/master/R/raw2temp.R
        # a detailed explanation of what is going on here can be found there
        -> common values are taken from same raw2temp.R
        """

        # constants
        ATA1 = 0.006569
        ATA2 = 0.01262
        ATB1 = -0.002276
        ATB2 = -0.00667
        ATX = 1.9

        # transmission through window (calibrated)
        emiss_wind = 1 - IRT
        refl_wind = 0

        # transmission through the air
        h2o = (RH / 100) * exp(
            1.5587
            + 0.06939 * (ATemp)
            - 0.00027816 * (ATemp) ** 2
            + 0.00000068455 * (ATemp) ** 3
        )
        tau1 = ATX * exp(-sqrt(OD / 2) * (ATA1 + ATB1 * sqrt(h2o))) + (1 - ATX) * exp(
            -sqrt(OD / 2) * (ATA2 + ATB2 * sqrt(h2o))
        )
        tau2 = ATX * exp(-sqrt(OD / 2) * (ATA1 + ATB1 * sqrt(h2o))) + (1 - ATX) * exp(
            -sqrt(OD / 2) * (ATA2 + ATB2 * sqrt(h2o))
        )

        # radiance from the environment
        raw_refl1 = PR1 / (PR2 * (exp(PB / (RTemp + 273.15)) - PF)) - PO
        raw_refl1_attn = (1 - E) / E * raw_refl1
        raw_atm1 = PR1 / (PR2 * (exp(PB / (ATemp + 273.15)) - PF)) - PO
        raw_atm1_attn = (1 - tau1) / E / tau1 * raw_atm1
        raw_wind = PR1 / (PR2 * (exp(PB / (IRWTemp + 273.15)) - PF)) - PO
        raw_wind_attn = emiss_wind / E / tau1 / IRT * raw_wind
        raw_refl2 = PR1 / (PR2 * (exp(PB / (RTemp + 273.15)) - PF)) - PO
        raw_refl2_attn = refl_wind / E / tau1 / IRT * raw_refl2
        raw_atm2 = PR1 / (PR2 * (exp(PB / (ATemp + 273.15)) - PF)) - PO
        raw_atm2_attn = (1 - tau2) / E / tau1 / IRT / tau2 * raw_atm2

        raw_obj = (
            raw / E / tau1 / IRT / tau2
            - raw_atm1_attn
            - raw_atm2_attn
            - raw_wind_attn
            - raw_refl1_attn
            - raw_refl2_attn
        )

        # temperature from radiance:
        try:
            with np.errstate(all="raise"):
                temp_celcius = PB / np.log(PR1 / (PR2 * (raw_obj + PO)) + PF) - 273.15

        except FloatingPointError:
            logger.warning(
                f"RuntimeWarning: invalid value encountered in log - "
                f"temp_celcius:\tOriginal temp_celcius = [nan ... nan] "
                f"= {PB} / np.log({PR1} / ({PR2} * ([{np.min(raw_obj)} ..."
                f" {np.max(raw_obj)}] + {PO})) + {PF}) - 273.15"
            )
            raise ValueError(
                "User-defined atmospheric values have cause the temperature "
                "calculations to malfunction! Please redefine and rerun the "
                "entire dataset!"
            )

        logger.debug(
            f"In {self.meta['SourceFile']}:\ttemp_celcius = "
            f"[{np.min(temp_celcius)} ... {np.max(temp_celcius)}]"
            f"= {PB} / np.log({PR1} / ({PR2} * ([{np.min(raw_obj)} ..."
            f" {np.max(raw_obj)}] + {PO})) + {PF}) - 273.15"
        )

        return temp_celcius

    @staticmethod
    def extract_float(dirty_str):
        """
        Extract the float value of a string, helpful for parsing the exiftool
        data.

        :param dirty_str: The string to parse the float from
        :return: The float parsed from the string
        """
        try:
            digits = re.findall(r"[-+]?\d*\.\d+|\d+", dirty_str)
        except TypeError:
            digits = [dirty_str]
        return float(digits[0])

    def plot(self, palette=cm.gnuplot2):
        """
        Plot the rgb and thermal image (easy to see the pixel values),
        include a matplotlib colormap to change the colors

        :param palette: A matplotlib colormap to display the thermal image in
        :return:
        """
        plt.subplot(1, 2, 1)
        plt.imshow(self.tir_image_np, cmap=palette)

        if self.rgb_image_np is not None:
            plt.subplot(1, 2, 2)
            plt.imshow(self.rgb_image_np)

        plt.show()

    def save_images(
        self, minTemp=None, maxTemp=None, bytesIO=False, tir_output_dir=None
    ):
        """
        Save the extracted images

        :param minTemp: (Optional) Manually set Tmin for the colormap to use
        :param maxTemp: (Optional) Manually set Tmax for the colormap to use
        :param bytesIO: (Optional) Return an array of BytesIO objects
        containing the images rather than saving to disk
        :param tir_output_dir: (Optional) Manually set output directory,
        if a different one is desired

        :return: Either a list of filenames where the images were save,
        or an array containing BytesIO objects of the output images
        """
        tir_output_filename = ""

        if (minTemp is not None and maxTemp is None) or (
            maxTemp is not None and minTemp is None
        ):
            raise Exception(
                "Specify BOTH a maximum and minimum temperature value, "
                "or use the default by specifying neither"
            )
        if maxTemp is not None and minTemp is not None and maxTemp <= minTemp:
            raise Exception("The maxTemp value must be greater than minTemp")

        if self.tir_image_np is None:
            self.tir_image_np = self.extract_thermal_image()

        if minTemp is not None and maxTemp is not None:
            thermal_normalized = (self.tir_image_np - minTemp) / (maxTemp - minTemp)
        else:
            thermal_normalized = (self.tir_image_np - np.amin(self.tir_image_np)) / (
                np.amax(self.tir_image_np) - np.amin(self.tir_image_np)
            )

        if not bytesIO:
            tir_output_filename_array = self.flir_img_filename.split(".")
            if tir_output_dir is None:
                tir_output_filename = (
                    tir_output_filename_array[0]
                    + "_thermal."
                    + tir_output_filename_array[1]
                )
            else:
                _, flir_img_name = os.path.split(tir_output_filename_array[0])
                tir_output_filename = Path(
                    tir_output_dir,
                    flir_img_name + "_thermal." + tir_output_filename_array[1],
                )

        return_array = []
        for palette in self.palettes:
            img_thermal = Image.fromarray(palette(thermal_normalized, bytes=True))
            # convert to jpeg and enhance
            img_thermal = img_thermal.convert("RGB")
            enhancer = ImageEnhance.Sharpness(img_thermal)
            img_thermal = enhancer.enhance(3)

            # extract original images exif data and save to new image
            img_orig = Image.open(self.flir_img_filename)
            exif_data_orig = img_orig.info["exif"]

            if bytesIO:
                if tir_output_dir is not None:
                    logger.debug(
                        f"Image {self.flir_img_filename} stored as BytesIO. "
                        f"Destination cannot be different to source directory."
                    )

                bytes = io.BytesIO()
                img_thermal.save(bytes, "jpeg", quality=100, exif=exif_data_orig)
                return_array.append(bytes)
            else:
                transformed_filename = transform_filename_into_directory(
                    tir_output_filename, str(palette.name)
                )
                filename_array = transformed_filename.split(".")
                filename = (
                    filename_array[0]
                    + "_"
                    + str(palette.name)
                    + "."
                    + filename_array[1]
                )
                if self.is_debug:
                    logger.debug(f"Saving Thermal image to: {filename}")

                img_thermal.save(filename, "jpeg", quality=100, exif=exif_data_orig)
                return_array.append(filename)

        return return_array


def transform_filename_into_directory(path: str, palette: str) -> str:
    """
    Creates a directory for the processed files color palette, if one doesn't
    exist
    :param path: path
    :param palette: the palette to create a directory for e.g. "bwr",
    :return: The new path for the file with the directory created and inserted
    into the string
    @author Conor Brosnan <c.brosnan@nationaldrones.com>
    """
    head, tail = os.path.split(path)
    directory = Path(head, palette)
    if not os.path.exists(directory):
        os.makedirs(directory)
    filename = Path(directory, tail)
    return filename
