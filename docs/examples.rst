********
Examples
********


Running prometheus
==================
The simplest way to run |Prometheus| is with the command-line script ``prometheus``.  The only required argument is the name of an image FITS file.

.. code-block:: bash

    prometheus image.fits -v 1

By default, |Prometheus| doesn't print anything to the screen.  That's why we set the ``--verbose`` or ``-v`` parameter.


Running Prometheus from Python
==============================
You can also run |Prometheus| directly from Python.  The :mod:`~prometheus.prometheus` module has a
:func:`~prometheus.prometheus.run` function that runs through all of the steps.

.. code-block:: python

    from prometheus import prometheus
    catalog, model, sky, psf = prometheus.run("image.fits", psfname="gaussian", verbose=True)

Step-by-step tutorial
=====================

.. toctree::
   :maxdepth: 1

   tutorial/extraction
   tutorial/measurements
   tutorial/psf
   tutorial/crowded
