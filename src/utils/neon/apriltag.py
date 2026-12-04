"""Small ctypes adapter for the official AprilTag 3 tagStandard52h13 detector."""
from __future__ import annotations

import ctypes as C
import ctypes.util
from pathlib import Path

import numpy as np
from utils.paths import DATA_DIR


class _Image(C.Structure):
    _fields_ = [("width", C.c_int32), ("height", C.c_int32), ("stride", C.c_int32),
                ("buf", C.POINTER(C.c_uint8))]


class _Array(C.Structure):
    _fields_ = [("el_sz", C.c_size_t), ("size", C.c_int), ("alloc", C.c_int),
                ("data", C.c_void_p)]


class _Detection(C.Structure):
    _fields_ = [("family", C.c_void_p), ("id", C.c_int), ("hamming", C.c_int),
                ("margin", C.c_float), ("H", C.c_void_p),
                ("center", C.c_double * 2), ("corners", (C.c_double * 2) * 4)]


class _Settings(C.Structure):
    _fields_ = [("nthreads", C.c_int), ("quad_decimate", C.c_float)]


class AprilTag52Detector:
    def __init__(self, library: Path | None = None):
        cached = DATA_DIR / "dependencies/apriltag/libapriltag.so"
        selected = str(library) if library else (str(cached) if cached.is_file() else ctypes.util.find_library("apriltag"))
        if not selected:
            raise FileNotFoundError("AprilTag 3 library missing; pass --apriltag-library /path/to/libapriltag.so (see docs/neon_imu.md)")
        self.path = selected
        lib = self.lib = C.CDLL(selected)
        for name in ("apriltag_detector_create", "tagStandard52h13_create"):
            getattr(lib, name).restype = C.c_void_p
        lib.apriltag_detector_add_family_bits.argtypes = [C.c_void_p, C.c_void_p, C.c_int]
        lib.apriltag_detector_detect.argtypes = [C.c_void_p, C.POINTER(_Image)]
        lib.apriltag_detector_detect.restype = C.POINTER(_Array)
        lib.apriltag_detections_destroy.argtypes = [C.POINTER(_Array)]
        lib.apriltag_detector_destroy.argtypes = [C.c_void_p]
        lib.tagStandard52h13_destroy.argtypes = [C.c_void_p]
        self.detector, self.family = lib.apriltag_detector_create(), lib.tagStandard52h13_create()
        settings = C.cast(self.detector, C.POINTER(_Settings)).contents
        settings.nthreads, settings.quad_decimate = 4, 1.0
        lib.apriltag_detector_add_family_bits(self.detector, self.family, 2)

    def detect(self, gray: np.ndarray) -> list[dict]:
        pixels = np.ascontiguousarray(gray, dtype=np.uint8)
        if pixels.ndim != 2:
            raise ValueError("AprilTag input must be grayscale")
        image = _Image(pixels.shape[1], pixels.shape[0], pixels.strides[0],
                       pixels.ctypes.data_as(C.POINTER(C.c_uint8)))
        array = self.lib.apriltag_detector_detect(self.detector, C.byref(image))
        try:
            a = array.contents
            entries = C.cast(a.data, C.POINTER(C.POINTER(_Detection)))
            return [{"id": entries[i].contents.id,
                     "hamming": entries[i].contents.hamming,
                     "margin": float(entries[i].contents.margin),
                     "corners": np.ctypeslib.as_array(entries[i].contents.corners).copy().tolist()}
                    for i in range(a.size)]
        finally:
            self.lib.apriltag_detections_destroy(array)

    def close(self):
        if self.detector:
            self.lib.apriltag_detector_destroy(self.detector)
            self.lib.tagStandard52h13_destroy(self.family)
            self.detector = self.family = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
