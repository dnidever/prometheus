************
Installation
************

Installing Prometheus
=====================

Install the distribution from PyPI and import it as ``prometheus``:

.. code-block:: bash

    python -m pip install theprometheus

For releases with binary wheels, pip automatically selects a wheel containing
the compiled C++ extension. The release matrix covers CPython 3.9 through 3.14 on glibc
Linux (x86-64 and AArch64), macOS (Intel and Apple Silicon), and 64-bit
Windows (x86-64). Other platforms may need to build from source.

The native sky estimator, detector, and aperture photometry are the defaults.
For the optional SEP backend, install the extra:

.. code-block:: bash

    python -m pip install "theprometheus[sep]"

.. _install-from-source:

Building from source
====================

A source installation requires a C++17 compiler. The build backend installs
the required build dependencies in an isolated environment.

.. code-block:: bash

    python -m pip install git+https://github.com/dnidever/prometheus

Building a release
==================

The Binary wheels GitHub Actions workflow builds and tests each wheel after
installation, and also builds a source archive. Workflow runs on branches and
pull requests produce downloadable artifacts. A published GitHub release with
a tag matching the distribution version (for example, ``v1.1.0``) triggers the
PyPI upload after all builds and tests succeed.

For PyPI Trusted Publishing, configure the ``theprometheus`` project with
owner ``dnidever``, repository ``prometheus``, workflow ``wheels.yml``, and
environment ``pypi``.
