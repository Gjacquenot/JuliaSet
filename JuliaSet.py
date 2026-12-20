#!/usr/bin/env python3
"""Create images or animations of Julia set fractals.

Requires numpy and matplotlib.
Creating a GIF requires ImageMagick (``magick`` or ``convert``).
Creating an MP4 video requires ffmpeg.

Examples::

    python JuliaSet.py --help
    python JuliaSet.py -s 501 -x 1.25 -k 0.285+0.01j
    python JuliaSet.py -s 501 -x 1.25 -k 0.285+0.01j 0.285+0.02j -n 50 -o animation.mp4
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from os import cpu_count
from pathlib import Path
from textwrap import dedent

import numpy as np
import numpy.typing as npt

DEFAULT_C = complex(0.285, 0.01)
DEFAULT_COLORMAP = "autumn"
DEFAULT_PATTERN = "abcde"
PATTERN_DESCRIPTION = {
    "a": "Real part of Z",
    "b": "Norm of Z",
    "c": "Imaginary part of Z",
    "d": "Convergence level",
    "e": "Ponderation between norm and convergence level",
}

FloatArray = npt.NDArray[np.float64]


def julia_set(
    w: int = 401,
    h: int = 401,
    c: complex = complex(0.0, 0.65),
    level: int = 255,
    re_min: float = -2.0,
    re_max: float = 2.0,
    im_min: float = -2.0,
    im_max: float = 2.0,
    max_abs: float = 6.0,
) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.uint8]]:
    """Iterate ``z -> z**2 + c`` on a ``w x h`` grid.

    Returns the final values of ``z`` and a convergence level per point.
    The level starts at ``level`` and decreases by 5 (modulo 256) at each
    iteration where ``|z| < max_abs``; the wrap-around produces the colour
    bands visible in the images.
    """
    real_range = np.linspace(re_min, re_max, w)
    imag_range = np.linspace(im_min, im_max, h)
    y, x = np.meshgrid(imag_range, real_range)
    z = x + 1j * y
    count = np.zeros(z.shape, dtype=np.int64)
    for _ in range(level):
        bounded = np.abs(z) < max_abs
        z[bounded] = z[bounded] * z[bounded] + c
        count[bounded] += 1
    z_level = np.mod(level - 5 * count, 256).astype(np.uint8)
    return z, z_level


def list_of_colormaps() -> list[str]:
    """Return the matplotlib colormap names, without the reversed ``_r`` ones."""
    import matplotlib as mpl

    return sorted(m for m in mpl.colormaps if not m.endswith("_r"))


def _normalize(a: FloatArray) -> FloatArray:
    span = np.ptp(a)
    return (a - np.min(a)) / span if span else np.zeros_like(a)


def make_image(
    data: FloatArray,
    outputname: str | Path | None = "res.png",
    xmin: float = 0.0,
    ymin: float = 0.0,
    xmax: float = 1.0,
    ymax: float = 1.0,
    dpi: int = 40,
    colormap: str = "hot",
) -> None:
    """Render ``data`` with ``contourf``, saved to ``outputname`` or shown on screen.

    With ``colormap="all"``, one image is created per available colormap.
    """
    import matplotlib.pyplot as plt

    def render(cmap: str, path: Path | None) -> None:
        fig = plt.figure(figsize=(xmax - xmin, ymax - ymin))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_axis_off()
        ax.contourf(data, cmap=cmap)
        if path is None:
            plt.show()
        else:
            fig.savefig(path, dpi=dpi)
        plt.close(fig)

    path = Path(outputname) if outputname else None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
    if colormap == "all":
        for cmap in list_of_colormaps():
            target = path.with_name(f"{path.stem}_{cmap}{path.suffix}") if path else Path(f"{cmap}.png")
            render(cmap, target)
    else:
        render(colormap, path)


def get_filename(colormap: str, c: complex, suffix: str = "") -> str:
    return f"{colormap}/res_{int(100000 * c.real):06d}_{int(100000 * c.imag):06d}{suffix}.png"


def get_filenames(colormap: str, cn: Sequence[complex], suffix: str = "") -> list[str]:
    return [get_filename(colormap, c, suffix) for c in cn]


def compute_pattern(
    c: complex = complex(0.0, 0.65),
    s: int = 401,
    x: float = 2.0,
    w: float = 0.75,
    pattern: str = DEFAULT_PATTERN,
) -> FloatArray:
    """Compute the side-by-side pictures selected by ``pattern``.

    ``w`` weights the norm against the convergence level for picture ``e``.
    """
    unknown = set(pattern) - set(PATTERN_DESCRIPTION)
    if not pattern or unknown:
        raise ValueError(f"Invalid pattern {pattern!r}: use letters among {''.join(PATTERN_DESCRIPTION)}")
    z, z_level = julia_set(w=s, h=s, c=c, re_min=-x, re_max=x, im_min=-x, im_max=x)
    max_norm = np.max(np.abs(z))
    if max_norm:
        z /= max_norm
    z_abs = np.abs(z)
    level = _normalize(z_level.astype(float))
    weighted = _normalize(0.5 / (w + 1.0) * (level + w * z_abs))
    pictures = {"a": np.real(z), "b": z_abs, "c": np.imag(z), "d": level, "e": weighted}
    return np.concatenate([pictures[p] for p in pattern], axis=1)


def create_one_julias_set(
    c: complex = complex(0.0, 0.65),
    colormap: str = "magma",
    outputname: str | Path | None = None,
    s: int = 401,
    x: float = 2.0,
    w: float = 0.75,
    pattern: str = DEFAULT_PATTERN,
) -> None:
    data = compute_pattern(c=c, s=s, x=x, w=w, pattern=pattern)
    make_image(data, outputname=outputname, xmax=len(pattern), colormap=colormap, dpi=s)


def _create_from_pair(pair: tuple[complex, str], **kwargs: object) -> None:
    c, outputname = pair
    create_one_julias_set(c=c, outputname=outputname, **kwargs)  # type: ignore[arg-type]


def create_several_julias_set(
    n: int,
    cn: Sequence[complex],
    colormap: str = "magma",
    s: int = 401,
    x: float = 2.0,
    pattern: str = DEFAULT_PATTERN,
    parallel: bool = False,
) -> list[str]:
    """Create ``n`` images for ``c`` linearly spaced between ``cn[0]`` and ``cn[1]``."""
    cs = [complex(c) for c in np.linspace(cn[0], cn[1], n)]
    outputnames = get_filenames(colormap, cs)
    job = partial(_create_from_pair, colormap=colormap, s=s, x=x, pattern=pattern)
    pairs = list(zip(cs, outputnames, strict=True))
    if parallel:
        with ProcessPoolExecutor(max_workers=max(1, (cpu_count() or 1) - 1)) as pool:
            list(pool.map(job, pairs))
    else:
        for pair in pairs:
            job(pair)
    return outputnames


def _require(*candidates: str) -> str:
    for exe in candidates:
        if path := shutil.which(exe):
            return path
    raise FileNotFoundError(f"None of {', '.join(candidates)} found on PATH")


def _frames(pngs: Sequence[str] | None, continuous: bool) -> list[str]:
    frames = list(pngs) if pngs is not None else sorted(str(p) for p in Path().glob("*.png"))
    if continuous:
        frames += frames[-2:0:-1]
    return frames


def create_animated_gif(
    filename: str = "juliaset.gif",
    pngs: Sequence[str] | None = None,
    continuous: bool = False,
) -> None:
    """Assemble PNG files into an animated GIF with ImageMagick."""
    exe = _require("magick", "convert")
    frames = _frames(pngs, continuous)
    subprocess.run([exe, "-antialias", "-density", "100", "-delay", "120", *frames, filename], check=True)


def create_animated_mp4(
    filename: str = "juliaset.mp4",
    pngs: Sequence[str] | None = None,
    framerate: int = 12,
    continuous: bool = False,
) -> None:
    """Assemble PNG files into an MP4 video with ffmpeg."""
    exe = _require("ffmpeg")
    frames = [Path(p).resolve() for p in _frames(pngs, continuous)]
    with tempfile.TemporaryDirectory() as tmp:
        listing = Path(tmp) / "frames.txt"
        lines = [f"file '{p}'\nduration {1.0 / framerate}\n" for p in frames]
        lines.append(f"file '{frames[-1]}'\n")
        listing.write_text("".join(lines))
        subprocess.run(
            [
                *(exe, "-y", "-f", "concat", "-safe", "0", "-i", str(listing)),
                # yuv420p (widely playable) needs even dimensions
                *("-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", filename),
            ],
            check=True,
        )


def get_description() -> str:
    return "Generate a julias set fractal curve"


def get_epilog() -> str:
    patterns = "\n".join(f"    {k} : {v}" for k, v in PATTERN_DESCRIPTION.items())
    epilog = dedent(
        """
        # Display help
        python JuliaSet.py --help

        # Create a Julia set fractal with k=0.285+0.01j with 501 points and a square with half-length of 1.25
        python JuliaSet.py -s 501 -x 1.25 -k 0.285+0.01j

        # Create an animation with 50 frames that covers from 0.285+0.01j to 0.285+0.02j
        python JuliaSet.py -s 501 -x 1.25 -k 0.285+0.01j 0.285+0.02j -n 50 -o animation.mp4

        # Same as previous but with fully developed arguments and parallel execution
        python JuliaSet.py --size 501 -x 1.25 -k 0.285+0.01j 0.285+0.02j --number 50 --parallel

        # Pattern describes the output displayed. Possible letters are:
        """
    )
    return f"{epilog}{patterns}\n\n# Available colormaps are\n{', '.join(list_of_colormaps())}\n"


class _Formatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=get_description(), epilog=get_epilog(), formatter_class=_Formatter)
    pa = parser.add_argument
    pa(
        "-k",
        type=complex,
        default=[DEFAULT_C],
        nargs="+",
        help="complex number used to create Julia set. Two numbers have to be given for animation.",
    )
    pa("-s", "--size", type=int, default=401, help="size of the generated image.")
    pa(
        "-x",
        type=float,
        default=2.0,
        help="domain size of the fractal. 2.0 means a [-2, +2] x [-2, +2] square will be created.",
    )
    pa(
        "-c",
        "--colormap",
        default=DEFAULT_COLORMAP,
        help='name of the matplotlib colormap to use. Using "all" creates images for all colormaps.',
    )
    pa(
        "--pattern",
        default=DEFAULT_PATTERN,
        help="pattern used to control output. A letter corresponds to a picture, "
        "several letters can be given. Description is given below.",
    )
    pa(
        "-o",
        "--output",
        default=None,
        help="name of the generated file. If not provided, result will display on screen.",
    )
    pa("-n", "--number", type=int, default=2, help="number of pictures to generate between two complex numbers.")
    pa("-p", "--parallel", action="store_true", help="create images in parallel, using (n-1) cores.")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if len(args.k) == 1:
        create_one_julias_set(
            c=args.k[0], colormap=args.colormap, outputname=args.output, s=args.size, x=args.x, pattern=args.pattern
        )
        return
    if len(args.k) != 2:
        parser.error("-k expects one number (image) or two numbers (animation)")
    output = args.output or "juliaset.mp4"
    if not output.lower().endswith((".gif", ".mp4")):
        parser.error("Invalid extension, one expects gif or mp4")
    outputnames = create_several_julias_set(
        n=args.number,
        cn=args.k,
        colormap=args.colormap,
        s=args.size,
        x=args.x,
        pattern=args.pattern,
        parallel=args.parallel,
    )
    if output.lower().endswith(".gif"):
        create_animated_gif(filename=output, pngs=outputnames, continuous=True)
    else:
        create_animated_mp4(filename=output, pngs=outputnames, continuous=True)


if __name__ == "__main__":
    main()
