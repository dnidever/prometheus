Example images
==============

Prometheus includes two images from real observations. Load either one
directly from Python without a separate download.

.. code-block:: python

   from prometheus import load_example, run

   image = load_example("nircam")
   catalog, model, sky, psf = run(image, npsfpix=15)

   decam_image = load_example("decam")
   decam_catalog, decam_model, decam_sky, decam_psf = run(decam_image, npsfpix=15)

.. figure:: _static/tutorial/real-example-images.png
   :width: 100%
   :alt: The bundled NIRCam cutout and DECam chip, displayed with independent intensity stretches.

   The bundled NIRCam F277W cutout and DECam r-band chip. Each panel uses
   its own intensity stretch.

The loader returns a :class:`~prometheus.ccddata.CCDData` with a science image,
per-pixel uncertainties, a mask, and celestial WCS. Coordinates are relative
to the loaded image. The examples are intended for exercising detection and
photometry. Cite the original observations and archive when using the data
in scientific work.

JWST/NIRCam F277W
-----------------

The NIRCam example is a central 768 by 768 pixel cutout of the long-wavelength
image ``jw02609001001_02101_00001_nrcalong_i2d.fits`` from JWST program 2609.
The cutout starts at zero-based pixel ``(x, y) = (653, 650)``. It retains the
science and uncertainty pixels in MJy/sr, and masks invalid or zero-weight
pixels. The WCS is adjusted for the cutout origin.

The observations are from the NASA/ESA/CSA James Webb Space Telescope and are
available through the Mikulski Archive for Space Telescopes at STScI.
See the `MAST mission acknowledgments <https://archive.stsci.edu/publishing/mission-acknowledgements>`_.

Blanco/DECam r band
-------------------

The DECam example is the full S30 chip, 4094 rows by 2046 columns, from exposure
187539 (``00187539_02.fits``), CTIO program 2013A-0411. It retains the science
pixels in ADU. The loader estimates uncertainties from the image, gain, and read
noise, and masks invalid pixels. The example file supplies no separate
instrument bad-pixel plane.

The data are from DECam on the Víctor M. Blanco 4-meter Telescope at Cerro Tololo
Inter-American Observatory. See the
`NOIRLab Astro Data Archive <https://astroarchive.noirlab.edu/>`_.
