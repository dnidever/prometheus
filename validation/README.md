# Synthetic photometry validation

Run from the repository root with the Prometheus version under test installed
and its C++ extension available.

```bash
python validation/run.py --output validation-report.json
```

The suite calls the public photometry pipeline on synthetic images with known
sky, source positions, and integrated fluxes. It covers a narrow Gaussian,
a broad Moffat, a Gaussian with lookup correction for broad wings, and an
asymmetric Penny profile with a lookup correction. Each case uses 196 stars
with varied brightness and subpixel positions. Three fixed random seeds
generate independent star catalogs, Poisson noise, and read noise.

The `subpixel-core` case adds a narrow, offset feature to a pixel-integrated
Gaussian core. A single centered analytic profile cannot reproduce this
asymmetry. The analytic shape and lookup are trained on a separate synthetic
image. Both are then evaluated with free flux and centroid on the same
held-out sources, starting from the same known source list. The check
requires the lookup to reduce median absolute flux error on common matches.
The JSON reports both profiles' errors and subpixel flux biases. Use this
fixture to compare lookup sampling schemes, for example with
`--case subpixel-core --lookup-core 1.0`. The injected center
refers to the primary component.

The runner uses one-to-one matches within one pixel and measures recovery,
median absolute relative flux error, and centroid RMS. The JSON report also
includes signed flux bias by brightness and subpixel position, the selected
PSF and lookup settings, and wall time. Flux truth is the sum over the injected
PSF footprint. The asymmetric source's reference position is its primary
component. The image has a supplied sky map to exercise its preservation
through the pipeline.

For a smaller run, select a case and seed.

```bash
python validation/run.py --case asymmetric-lookup --seed 901
```

The checks in `run.py` use scenario-specific limits so material changes in
recovery or photometric accuracy cause a nonzero exit status. Wall time is
reported for comparison across runs. The suite runs independently of pytest.

## Multi-exposure forced photometry

```bash
python validation/forced.py --output forced-report.json
```

The default uses ten rotated and dithered exposures and 225 injected sources
with independent fluxes and linear proper motions. The report checks recovery,
convergence, astrometry, photometry, and scratch cleanup. Use `--size` to
increase the exposure dimensions for memory and I/O checks and
`--scratch-dir` to choose the parent location for temporary files. Use
`--ram-budget-mib 0` to exercise the memory-mapped path for every exposure.

## Joint detection

Run `python validation/joint_detection.py --output joint-report.json`
from a source checkout. The script uses independent Gaussian noise with
the supplied pixel errors and runs the detector on stars plus noise,
stars alone, and noise alone. Use `--figure joint-validation.pdf` for
the joint map cutout and score distributions (requires Matplotlib).

## Manuscript benchmarks and figures

Run these commands from the repository root after installing the current
checkout. Matplotlib is required to generate the figures.

```sh
python -m validation.make_allstar_fixture benchmark-output/nircam
python -m validation.allstar_benchmark benchmark-output/nircam \
    --dao-bin /path/to/daophot/bin --output-dir benchmark-output
python -m validation.allframe_benchmark --stars 20000 --visits 20 --size 2048 \
    --repeats 1 --dao-bin /path/to/daophot/bin --output-dir benchmark-output
python -m validation.paper_figures.close_pair benchmark-output/figures
python -m validation.paper_figures.joint_recovery benchmark-output/figures
python -m validation.coadd --figure benchmark-output/figures/coadd.pdf
```

The NIRCam fixture includes the derived injected positions and fluxes and the
detector mask, so the generator does not need the original FITS exposure.
The ALLFRAME driver generates all exposures and saves the DAOPHOT options,
affine transformations, catalogs and logs alongside its JSON report. The
default smaller ALLFRAME case uses 225 stars and ten visits. Pass
`--no-freeze` to run the all-active Prometheus comparison.

The DAOPHOT tools are external dependencies. The reported comparisons used
a local FITS-capable GNU Fortran build compiled with `-O2 -std=legacy
-fd-lines-as-comments`. The ALLFRAME build used `RAT=1` and derived each
visit's fit radius from its fitted PSF. The driver checks the resulting
radii against the output headers and uses the same radii for Prometheus.
The `paper-results/` directory contains the original machine-readable
results. The recorded wall times include fit initialization and output
handling for each program and exclude PSF construction.
