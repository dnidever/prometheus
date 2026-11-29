#!/usr/bin/env python

from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

setup(
    ext_modules=[
        Pybind11Extension(
            "prometheus._models_cpp",
            ["prometheus/cpp/models.cpp", "prometheus/cpp/extraction.cpp"],
            cxx_std=17,
        ),
    ],
    cmdclass={"build_ext": build_ext},
    scripts=["bin/prometheus"],
)
