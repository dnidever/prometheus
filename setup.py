#!/usr/bin/env python

#from distutils.core import setup
from setuptools import setup, find_packages
from pybind11.setup_helpers import Pybind11Extension, build_ext

# Change name to "theprometheus" when you want to
#  load to PYPI
pypiname = 'theprometheus'

setup(name="prometheus",
      version='1.0.27',
      description='PSF Photometry Software',
      author='David Nidever',
      author_email='dnidever@montana.edu',
      url='https://github.com/dnidever/prometheus',
      packages=find_packages(exclude=["tests"]),
      ext_modules=[
          Pybind11Extension(
              "prometheus._models_cpp",
              ["prometheus/cpp/models.cpp", "prometheus/cpp/extraction.cpp"],
              cxx_std=17,
          ),
      ],
      cmdclass={"build_ext": build_ext},
      scripts=['bin/prometheus'],
      requires=['numpy','astropy(>=4.0)','scipy','dlnpyutils','sep','extension_helpers',
                'photutils','skimage','dill'],
#      include_package_data=True,
)
