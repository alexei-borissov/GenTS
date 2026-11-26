Installation
============

GenTS is available for download as a Python package through the Python Package Index (PyPI) or as a container.

PyPI
----

Pip can be used to install GenTS and its Python dependencies in a compatible
virtual environment. The real-information wrapper and native library must be
installed separately, as described below.

.. code-block:: console

    pip install gents

Container
---------

GenTS is available in a pre-built Docker image from DockerHub at `agentoxygen/gents`. Most HPC container platforms such as Singularity and Apptainer natively support pulling from DockerHub. For calling the CLI:

.. code-block:: console

    apptainer run docker://agentoxygen/gents:latest run_gents --help

Similarly, for accessing the Python environment:

.. code-block:: console

    apptainer run docker://agentoxygen/gents:latest python

Source
------

First, clone the GitHub repository.

.. code-block:: console

    git clone https://github.com/AgentOxygen/GenTS.git
    cd GenTS

Then, create or activate a Python virtual environment (using ``conda``, ``uv``, or Python 3 ``venv``) and install the package locally using ``pip``.

.. code-block:: console

    pip install -e .

Real-information and DSSIM
-------------------------

GenTS imports the real-information Python wrapper, which in turn loads its
native ``bit_info`` library. Build and install real-information separately
according to its ``README.md``; use an allocated compute node for significant
builds. From its source directory, for example:

.. code-block:: console

    cmake -S . -B build -DBUILD_TESTING=OFF -DCMAKE_INSTALL_PREFIX="$PWD/install"
    cmake --build build --parallel 2
    cmake --install build

Put that installation prefix on ``PYTHONPATH`` so Python can import its
``real_info.py``. The wrapper normally locates the library relative to the
prefix; set ``REAL_INFO_LIB_PATH`` to the full shared-library path to override
that lookup. A wrapper and library from matching builds are required. The
workspace layout also supports an ``install/real-information`` prefix next to
the GenTS source tree. These dependencies are needed when importing GenTS
time-series processing, even if a particular run does not shave bits.

DSSIM policies additionally require the optional quality dependencies. Install
them with ``pip install 'gents[quality]'`` or, from the GenTS source directory,
``pip install -e '.[quality]'``. This adds xarray, SciPy, ldcpy and Astropy.

Container builds
----------------

Alternatively, you can build the Docker image and run a Python virtual environment with only GenTS and its full dependencies installed:

.. code-block:: console

    docker build -t gents:latest .
    docker run --rm -it -v .:/usr/local/gents gents python

You can also reference the ``Dockerfile`` in the GenTS source code repository for how to install from source, specifically using ``uv``.