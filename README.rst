
Prometheus
==========

.. image:: https://raw.githubusercontent.com/dnidever/prometheus/main/docs/_static/prometheus-logo.png
   :alt: Prometheus logo, a white star inside a flame
   :width: 150px
   :align: center

PSF photometry package.

Authors
-------

- **David Nidever** (Montana State University)

Installation
------------

Install the distribution from PyPI::

    python -m pip install theprometheus

Import it as ``prometheus``.

Native sky estimation, source detection, and aperture photometry are the
defaults. Install ``theprometheus[sep]`` to use the comparison backend,
then select ``detmethod="sep"`` in ``prometheus.run`` or ``method="sep"`` in
the standalone detection and aperture routines.

Attribution
-----------
    
.. image:: https://zenodo.org/badge/DOI/10.5281/zenodo.5639516.svg
   :alt: Zenodo DOI 10.5281/zenodo.5639516
   :target: https://doi.org/10.5281/zenodo.5639516
    
Documentation
-------------

.. image:: https://readthedocs.org/projects/theprometheus/badge/?version=latest
        :target: https://theprometheus.readthedocs.io/en/latest/

See `the documentation <https://theprometheus.readthedocs.io/en/latest/>`_ for information on how
to install and use Prometheus.

Synthetic validation
--------------------

The `validation suite <validation/README.md>`_ runs the photometry pipeline
on images with injected fluxes and positions.

License
-------

.. image:: http://img.shields.io/badge/license-MIT-blue.svg?style=flat
        :target: https://github.com/dnidever/prometheus/blob/main/LICENSE
