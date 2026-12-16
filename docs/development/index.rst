.. _development:

Developing for lkdata
=====================

The *lkdata* package is a *lightkurve* module.
Lightkurve is an open-source, community driven set of modules.
We strongly encourage users to contribute and develop new features for Lightkurve.
These pages how to contribute Pull Requests and Issues on github for improvements.
These pages also discuss how to compile our documentation (including this page!).
Use the menu bar on the left to scroll through the docs or click below.

Developer documentation
-----------------------

.. toctree::
    :maxdepth: 1

    contributing.rst
    documentation.rst

Setting up a Development Environment
====================================

To set up a development environment for lkdata you can follow the steps below.

Fork lkdata's GitHub repository
-------------------------------

The first step is to create a copy of lkdata's GitHub repository by logging into GitHub, browsing to
`https://github.com/lightkurve/lkdata <https://github.com/lightkurve/lkdata>`_,
and clicking the ``Fork`` button in the top right corner.

Clone the fork to your computer
-------------------------------

Head to a local directory of your choice and download your fork:

.. code-block:: bash

    $ git clone https://github.com/YOUR-GITHUB-USERNAME/lkdata.git


.. _install-dev-env:

Install the development environment
-----------------------------------

Lightkurve uses the `uv <https://docs.astral.sh/uv/>`_ package to create an isolated development
environment which you can use to modify and test changes to the source code without interfering with
your existing Python environments.

First, `install uv <https://docs.astral.sh/uv/getting-started/installation/>`_,
then you can set up the environment as follows:

.. code-block:: bash

    $ cd /path/to/lkdata
    $ make install

This will both install a virtual environment in .venv in the lkdata home directory
based on the pyproject.toml file, and installs `pre-commit hooks <https://prek.j178.dev/>`_.

A key advantage of the development environment is that any changes you make to the Lightkurve source
code will be reflected right away, i.e., there is no need to re-install Lightkurve or the environment
after every change.

It is also possible to install the package without pre-commit hooks by running ``uv sync``
instead of ``make install`` as described above.

To run code in the development environment, you will need to prefix every Python command with
``uv run``. For example:

.. code-block:: bash

    $ uv run python YOUR-SCRIPT.py
    $ uv run jupyter notebook
    $ uv run pytest  # runs all the unit tests

Add a link to the main repository to your git environment
---------------------------------------------------------

To be able to pull in any recent changes, we need to tell your copy of lightkurve
where the upstream repository is located:

.. code-block:: bash

    $ git remote add upstream https://github.com/lightkurve/lkdata.git

To verify that everything is setup correctly, execute:

.. code-block:: bash

    $ git remote -v

You should see something like this:

.. code-block:: bash

    origin	https://github.com/YOUR-GITHUB-USERNAME/lkdata.git (fetch)
    origin	https://github.com/YOUR-GITHUB-USERNAME/lkdata.git (push)
    upstream	https://github.com/lightkurve/lkdata.git (fetch)
    upstream	https://github.com/lightkurve/lkdata.git (push)

Pre-commit hooks
----------------

This is going to stop anyone from committing anything
to their branch that breaks our standards. That means linted,
formatted code, well written markdown files, checking with mypy etc.
This means it’s going to be harder (but not impossible) for you to
open a PR against lightkurve that doesn’t have these things fixed.
This is much more strict than V2.

Pre-commit hooks can be bypassed for a commit by using the ``--no-verify`` flag.
If you skip the hooks, it is highly recommended that you run the hooks on all
files by running ``uv run prek -a`` locally before submitting a PR as these hooks
are part of the CI checks.
