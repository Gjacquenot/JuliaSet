# Julia set

[![CI](https://github.com/gjacquenot/JuliaSet/actions/workflows/ci.yml/badge.svg)](https://github.com/gjacquenot/JuliaSet/actions/workflows/ci.yml)

This repository contains a single Python script to create
nice images or animations of Julia sets.

## Installation

Python 3.10 or newer is required, with `numpy` and `matplotlib`.

```bash
pip install .
```

This installs the `juliaset` command; `python JuliaSet.py` works too.
Animations additionally need [ffmpeg](https://ffmpeg.org/) (MP4) or
[ImageMagick](https://imagemagick.org/) (GIF) on the `PATH`.

## Usage

```text
usage: JuliaSet.py [-h] [-k K [K ...]] [-s SIZE] [-x X] [-c COLORMAP]
                   [--pattern PATTERN] [-o OUTPUT] [-n NUMBER] [-p]

Generate a julias set fractal curve

options:
  -h, --help            show this help message and exit
  -k K [K ...]          complex number used to create Julia set. Two numbers
                        have to be given for animation. (default:
                        [(0.285+0.01j)])
  -s, --size SIZE       size of the generated image. (default: 401)
  -x X                  domain size of the fractal. 2.0 means a [-2, +2] x
                        [-2, +2] square will be created. (default: 2.0)
  -c, --colormap COLORMAP
                        name of the matplotlib colormap to use. Using "all"
                        creates images for all colormaps. (default: autumn)
  --pattern PATTERN     pattern used to control output. A letter corresponds
                        to a picture, several letters can be given.
                        Description is given below. (default: abcde)
  -o, --output OUTPUT   name of the generated file. If not provided, result
                        will display on screen. (default: None)
  -n, --number NUMBER   number of pictures to generate between two complex
                        numbers. (default: 2)
  -p, --parallel        create images in parallel, using (n-1) cores.
                        (default: False)
```

```text
# Display help
python JuliaSet.py --help

# Create a Julia set fractal with k=0.285+0.01j with 501 points and a square with half-length of 1.25
python JuliaSet.py -s 501 -x 1.25 -k 0.285+0.01j

# Create an animation with 50 frames that covers from 0.285+0.01j to 0.285+0.02j
python JuliaSet.py -s 501 -x 1.25 -k 0.285+0.01j 0.285+0.02j -n 50 -o animation.mp4

# Same as previous but with fully developed arguments and parallel execution
python JuliaSet.py --size 501 -x 1.25 -k 0.285+0.01j 0.285+0.02j --number 50 --parallel

# Pattern describes the output displayed. Possible letters are:
    a : Real part of Z
    b : Norm of Z
    c : Imaginary part of Z
    d : Convergence level
    e : Ponderation between norm and convergence level
```

Available colormaps (from matplotlib) are:

```text
Accent, Blues, BrBG, BuGn, BuPu, CMRmap, Dark2, GnBu, Grays, Greens, Greys, OrRd,
Oranges, PRGn, Paired, Pastel1, Pastel2, PiYG, PuBu, PuBuGn, PuOr, PuRd, Purples, RdBu,
RdGy, RdPu, RdYlBu, RdYlGn, Reds, Set1, Set2, Set3, Spectral, Wistia, YlGn, YlGnBu,
YlOrBr, YlOrRd, afmhot, autumn, berlin, binary, bone, brg, bwr, cividis, cool, coolwarm,
copper, cubehelix, flag, gist_earth, gist_gray, gist_grey, gist_heat, gist_ncar,
gist_rainbow, gist_stern, gist_yarg, gist_yerg, gnuplot, gnuplot2, gray, grey, hot, hsv,
inferno, jet, magma, managua, nipy_spectral, ocean, okabe_ito, pink, plasma, prism,
rainbow, seismic, spring, summer, tab10, tab20, tab20b, tab20c, terrain, turbo,
twilight, twilight_shifted, vanimo, viridis, winter
```

![](images/seismic/im_01001_1250_028500_001000_e.png)

![](https://upload.wikimedia.org/wikipedia/commons/3/3f/JuliaSetOrange.gif)

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
```

Continuous integration runs linting and tests on every push and pull request
(GitHub Actions, see `.github/workflows/ci.yml`).
