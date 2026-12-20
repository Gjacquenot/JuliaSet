import shutil

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

import JuliaSet as js


def legacy_julia_level(w, h, c, level=255, lim=2.0, max_abs=6):
    """Reference implementation of the original uint8 (wrapping) algorithm."""
    y, x = np.meshgrid(np.linspace(-lim, lim, h), np.linspace(-lim, lim, w))
    z = x + 1j * y
    z_level = level * np.ones(z.shape, dtype=np.uint8)
    for _ in range(level):
        bb = np.abs(z) < max_abs
        z[bb] = z[bb] * z[bb] + c
        z_level[bb] -= 5
    return z, z_level


def test_julia_set_shapes_and_types():
    z, z_level = js.julia_set(w=31, h=21, c=js.DEFAULT_C)
    assert z.shape == z_level.shape == (31, 21)
    assert z.dtype == np.complex128
    assert z_level.dtype == np.uint8


def test_julia_set_matches_original_algorithm():
    z, z_level = js.julia_set(w=41, h=41, c=js.DEFAULT_C)
    z_ref, level_ref = legacy_julia_level(41, 41, js.DEFAULT_C)
    np.testing.assert_array_equal(z_level, level_ref)
    np.testing.assert_allclose(z, z_ref)


@pytest.mark.parametrize("pattern", ["a", "de", "abcde"])
def test_compute_pattern(pattern):
    data = js.compute_pattern(s=20, pattern=pattern)
    assert data.shape == (20, 20 * len(pattern))
    assert np.all(np.isfinite(data))


@pytest.mark.parametrize("pattern", ["", "xyz", "abz"])
def test_compute_pattern_rejects_invalid(pattern):
    with pytest.raises(ValueError, match="Invalid pattern"):
        js.compute_pattern(s=10, pattern=pattern)


def test_get_filename():
    assert js.get_filename("hot", complex(0.5, 0.25)) == "hot/res_050000_025000.png"
    assert js.get_filenames("hot", [0.125 + 0.75j], "_x") == ["hot/res_012500_075000_x.png"]


def test_list_of_colormaps():
    cmaps = js.list_of_colormaps()
    assert "autumn" in cmaps
    assert not any(c.endswith("_r") for c in cmaps)
    assert cmaps == sorted(cmaps)


def test_create_one_julias_set(tmp_path):
    out = tmp_path / "sub" / "julia.png"
    js.create_one_julias_set(c=js.DEFAULT_C, colormap="hot", outputname=out, s=30, pattern="ab")
    assert out.read_bytes().startswith(b"\x89PNG")


def test_make_image_all_colormaps(tmp_path, monkeypatch):
    monkeypatch.setattr(js, "list_of_colormaps", lambda: ["hot", "viridis"])
    js.make_image(np.random.default_rng(0).random((5, 5)), outputname=tmp_path / "im.png", colormap="all")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["im_hot.png", "im_viridis.png"]


def test_create_several_julias_set(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    names = js.create_several_julias_set(n=3, cn=[0.285 + 0.01j, 0.285 + 0.02j], colormap="hot", s=20, pattern="e")
    assert len(names) == 3
    assert all((tmp_path / n).is_file() for n in names)


def test_main_single_image(tmp_path):
    out = tmp_path / "cli.png"
    js.main(["-s", "20", "-k", "0.285+0.01j", "--pattern", "e", "-o", str(out)])
    assert out.is_file()


def test_main_rejects_bad_extension(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        js.main(["-k", "0.1+0.1j", "0.2+0.2j", "-o", "anim.avi"])


def test_help_lists_patterns(capsys):
    with pytest.raises(SystemExit):
        js.main(["--help"])
    assert "Convergence level" in capsys.readouterr().out


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_main_animation_mp4(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    js.main(["-s", "21", "-k", "0.285+0.01j", "0.285+0.02j", "-n", "3", "--pattern", "e", "-o", "anim.mp4"])
    assert (tmp_path / "anim.mp4").stat().st_size > 0


@pytest.mark.skipif(not (shutil.which("magick") or shutil.which("convert")), reason="ImageMagick not installed")
def test_main_animation_gif(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    js.main(["-s", "21", "-k", "0.285+0.01j", "0.285+0.02j", "-n", "3", "--pattern", "e", "-o", "anim.gif"])
    assert (tmp_path / "anim.gif").read_bytes().startswith(b"GIF")
