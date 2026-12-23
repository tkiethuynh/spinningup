============
Installation
============


.. contents:: Table of Contents

Spinning Up requires Python3, Gymnasium, and OpenMPI. 

Spinning Up is supported on Linux and macOS. It includes Gymnasium's `Classic Control`_ and open-source `MuJoCo`_ environments by default; install ``.[box2d]`` for `Box2D`_ environments such as ``LunarLander-v3``.

.. _`Classic Control`: https://gymnasium.farama.org/environments/classic_control/
.. _`Box2d`: https://gymnasium.farama.org/environments/box2d/
.. _`MuJoCo`: https://mujoco.org/

Installing Python
=================

We recommend installing Python through Anaconda. Anaconda is a library that includes Python and many useful packages for Python, as well as an environment manager called conda that makes package management simple.

Follow `the installation instructions`_ for Anaconda here. Download and install Anaconda3. Then create a conda Python 3.12 env (Python 3.10–3.13 supported) for organizing packages used in Spinning Up:

.. parsed-literal::

    conda create -n spinningup python=3.12

To use Python from the environment you just created, activate the environment with:

.. parsed-literal::

    conda activate spinningup

.. _`the installation instructions`: https://docs.continuum.io/anaconda/install/


Installing OpenMPI
==================

Ubuntu 
------

.. parsed-literal::

    sudo apt-get update && sudo apt-get install -y openmpi-bin libopenmpi-dev swig python3-dev


Mac OS X
--------
Installation of system packages on Mac requires Homebrew_. With Homebrew installed, run the follwing:

.. parsed-literal::

    brew install openmpi swig

.. _Homebrew: https://brew.sh

Installing Spinning Up
======================

.. parsed-literal::

    git clone https://github.com/tkiethuynh/spinningup.git
    cd spinningup
    pip install -e ".[pytorch]"

Available extras:

- ``.[pytorch]`` (recommended): PyTorch backend.
- ``.[tf2]``: TensorFlow 2 backend.
- ``.[all]``: Both PyTorch and TensorFlow 2 (aligned on CUDA 12 / cuDNN 9), plus Box2D and Atari.
- CPU-only PyTorch (no CUDA libraries): install ``pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu`` followed by ``pip install -e .``.
- ``.[box2d]``: Optional `Gymnasium`_ Box2D environments (e.g., ``LunarLander-v3``).

.. _`Gymnasium`: https://github.com/Farama-Foundation/Gymnasium

Docker / Dev Container (Optional)
=================================

For zero-setup onboarding or reproducible headless runs without installing OpenMPI locally, you can use the included ``Dockerfile`` and ``.devcontainer/`` configuration:

.. parsed-literal::

    # Build with PyTorch (default), TF2, or all extras
    docker build -t spinningup .
    # docker build --build-arg EXTRAS=all -t spinningup:all .

    # Run interactively (add --gpus all for NVIDIA GPU support)
    docker run --rm -it -v "$PWD/data:/workspace/data" spinningup \\
        python -m spinup.run ppo --env CartPole-v1 --exp_name docker_ppo --epochs 10

VS Code users can also open the repository directly in the included ``.devcontainer/``.

Check Your Install
==================

To see if you've successfully installed Spinning Up, try running PPO in the ``CartPole-v1`` (or ``LunarLander-v3`` with ``.[box2d]``) environment with

.. parsed-literal::

    python -m spinup.run ppo --hid "[32,32]" --env CartPole-v1 --exp_name installtest --gamma 0.999

This runs quickly so you can see learning progress right away.

After it finishes training, watch a video of the trained policy with

.. parsed-literal::

    python -m spinup.run test_policy data/installtest/installtest_s0

And plot the results with

.. parsed-literal::

    python -m spinup.run plot data/installtest/installtest_s0


MuJoCo Environments
===================

Gymnasium's modern ``v5`` MuJoCo environments use the free, open-source `MuJoCo`_ Python bindings and are included automatically when installing Spinning Up.

Check that MuJoCo environments are working by running PPO in ``Walker2d-v5``:

.. parsed-literal::

    python -m spinup.run ppo --hid "[32,32]" --env Walker2d-v5 --exp_name mujocotest
