"""
EK80 files that mix waveforms or multiplex channels, on real NOAA raw files.

The files are small public files from the NOAA Water Column Sonar Data archive
(https://registry.opendata.aws/ncei-wcsd-archive/), fetched with pooch on first use:

- EX1903L2 (Okeanos Explorer, 2019): three GPT channels in CW (power samples) and a
  WBT 70 kHz channel in FM (45-90 kHz, complex samples) in the same file, and an
  all-CW file from the same cruise.
- RR2205 (Roger Revelle, 2022): WBT channels in CW (complex samples) that ping in
  turn, so each channel transmits in a different ping.

The tests are marked ``network`` and are skipped when a file cannot be downloaded.
"""

import numpy as np
import pooch
import pytest
import xarray as xr

import echopype as ep

NCEI_RAW = "https://noaa-wcsd-pds.s3.amazonaws.com/data/raw"

FILES = {
    "ex1903_mixed_fm": (
        f"{NCEI_RAW}/Okeanos_Explorer/EX1903L2/EK60/EX1903L2_EK60-D20190707-T212006.raw",
        "sha256:6fd5135e09e55ffc2bfb0971ca8ca915daed77bc9093b8ff5d5457881f59678e",
    ),
    "ex1903_all_cw": (
        f"{NCEI_RAW}/Okeanos_Explorer/EX1903L2/EK60/EX1903L2_EK60-D20190707-T224913.raw",
        "sha256:5abdc83374ef7144b2328d02287ebd6f372aa2fea5ba3b0509d1b1998453a0c1",
    ),
    "rr2205_multiplexed_cw": (
        f"{NCEI_RAW}/Roger_Revelle/RR2205/EK80/D20220628-T124501.raw",
        "sha256:241ae997a1b3b09bcbbff52e05a5f5c2e03dfa7200af81c1edce8e12340104c7",
    ),
}

GPT_CHANNELS = {
    "GPT 009072066c0e-1 ES18": 18000.0,
    "GPT 009072033ffa-1 ES120-7C": 120000.0,
    "GPT 009072034253-1 ES200-7C": 200000.0,
}
WBT_FM_CHANNEL = "WBT 746998-15 ES70-7C"

pytestmark = [pytest.mark.network, pytest.mark.integration]


def _fetch(key):
    url, known_hash = FILES[key]
    try:
        return pooch.retrieve(
            url,
            known_hash=known_hash,
            fname=url.rsplit("/", 1)[-1],
            path=pooch.os_cache("echopype") / "ncei-wcsd",
            progressbar=False,
        )
    except Exception as e:  # network down, archive unavailable
        pytest.skip(f"cannot download {url}: {e}")


@pytest.fixture(scope="module")
def ed_mixed_fm():
    return ep.open_raw(_fetch("ex1903_mixed_fm"), sonar_model="EK80")


@pytest.fixture(scope="module")
def ed_all_cw():
    return ep.open_raw(_fetch("ex1903_all_cw"), sonar_model="EK80")


@pytest.fixture(scope="module")
def ed_multiplexed_cw():
    return ep.open_raw(_fetch("rr2205_multiplexed_cw"), sonar_model="EK80")


def _medians(ds_Sv):
    return {
        str(ch): float(np.nanmedian(ds_Sv["Sv"].sel(channel=ch).values))
        for ch in ds_Sv["channel"].values
    }


def _transmitted(transmit_type):
    return isinstance(transmit_type, str) and transmit_type not in ("", "nan", "None")


def test_mixed_cw_fm_file_beam_groups(ed_mixed_fm):
    """CW power channels and the FM complex channel go into separate beam groups."""
    descr = ed_mixed_fm["Sonar"]["waveform_encode_descr"].values.tolist()
    assert descr == ["complex_FM", "power"]

    fm = ed_mixed_fm["Sonar/Beam_group1"]
    assert fm["channel"].values.tolist() == [WBT_FM_CHANNEL]
    assert set(np.unique(fm["transmit_type"].values)) == {"LFM"}

    cw = ed_mixed_fm["Sonar/Beam_group2"]
    assert set(cw["channel"].values.tolist()) == set(GPT_CHANNELS)
    assert set(np.unique(cw["transmit_type"].values)) == {"CW"}


def test_mixed_cw_fm_file_compute_Sv_cw(ed_mixed_fm):
    ds_Sv = ep.calibrate.compute_Sv(ed_mixed_fm, waveform_mode="CW", encode_mode="power")
    freqs = dict(zip(ds_Sv["channel"].values.tolist(), ds_Sv["frequency_nominal"].values))
    assert freqs == GPT_CHANNELS
    medians = _medians(ds_Sv)
    assert medians == pytest.approx(
        {
            "GPT 009072066c0e-1 ES18": -77.800,
            "GPT 009072033ffa-1 ES120-7C": -52.067,
            "GPT 009072034253-1 ES200-7C": -24.284,
        },
        abs=0.01,
    )


@pytest.mark.parametrize("waveform_mode", ["FM", "BB"])
def test_mixed_cw_fm_file_compute_Sv_fm(ed_mixed_fm, waveform_mode):
    """FM is accepted as an alias of BB; the FM channel is pulse-compressed."""
    ds_Sv = ep.calibrate.compute_Sv(ed_mixed_fm, waveform_mode=waveform_mode, encode_mode="complex")
    assert ds_Sv["channel"].values.tolist() == [WBT_FM_CHANNEL]
    assert ds_Sv["frequency_nominal"].values.tolist() == [70000.0]
    assert ds_Sv.sizes["ping_time"] == 33
    assert _medians(ds_Sv) == pytest.approx({WBT_FM_CHANNEL: -60.358}, abs=0.01)


def test_all_cw_file_has_no_fm_group(ed_all_cw):
    """A file without FM pings has a single power group and no FM Sv."""
    assert ed_all_cw["Sonar"]["waveform_encode_descr"].values.tolist() == ["power"]
    ds_Sv = ep.calibrate.compute_Sv(ed_all_cw, waveform_mode="CW", encode_mode="power")
    assert set(ds_Sv["channel"].values.tolist()) == set(GPT_CHANNELS) | {WBT_FM_CHANNEL}
    with pytest.raises(RuntimeError, match="No beam group"):
        ep.calibrate.compute_Sv(ed_all_cw, waveform_mode="FM", encode_mode="complex")


@pytest.mark.parametrize("engine", ["zarr", "netcdf4"])
def test_mixed_cw_fm_file_save_roundtrip(ed_mixed_fm, tmp_path, engine):
    """Both beam groups survive a save, and Sv from the reopened file is unchanged."""
    suffix = ".zarr" if engine == "zarr" else ".nc"
    out = tmp_path / f"mixed{suffix}"
    if engine == "zarr":
        ed_mixed_fm.to_zarr(out, overwrite=True)
    else:
        ed_mixed_fm.to_netcdf(out, overwrite=True)
    ed = ep.open_converted(out)

    assert ed["Sonar"]["waveform_encode_descr"].values.tolist() == ["complex_FM", "power"]
    for mode, encode in (("CW", "power"), ("FM", "complex")):
        expected = ep.calibrate.compute_Sv(ed_mixed_fm, waveform_mode=mode, encode_mode=encode)
        actual = ep.calibrate.compute_Sv(ed, waveform_mode=mode, encode_mode=encode)
        xr.testing.assert_allclose(actual["Sv"], expected["Sv"])


def test_multiplexed_cw_channels_all_calibrated(ed_multiplexed_cw):
    """Channels that ping in turn each keep their own pings in Sv.

    Reading the transmit type from the first ping only kept the one channel that
    transmitted in it.
    """
    beam = ed_multiplexed_cw["Sonar/Beam_group1"]
    assert ed_multiplexed_cw["Sonar"]["waveform_encode_descr"].values.tolist() == ["complex_CW"]
    transmitted = np.vectorize(_transmitted, otypes=[bool])(
        beam["transmit_type"].transpose("channel", "ping_time").values
    )
    assert beam.sizes["channel"] == 4
    # every channel transmits in exactly one ping, each in a different one
    assert transmitted.sum(axis=1).tolist() == [1, 1, 1, 1]
    assert transmitted.sum(axis=0).tolist() == [1, 1, 1, 1]

    ds_Sv = ep.calibrate.compute_Sv(ed_multiplexed_cw, waveform_mode="CW", encode_mode="complex")
    assert ds_Sv.sizes["channel"] == 4
    pings_with_data = (
        np.isfinite(ds_Sv["Sv"]).any("range_sample").transpose("channel", "ping_time").values
    )
    np.testing.assert_array_equal(pings_with_data, transmitted)


def _env_per_channel_and_ping(ds_Sv, sound_speed, absorption):
    """env_params on (channel, time1), as oceanstream builds them from CTD casts."""
    channels = ds_Sv["channel"].values
    pings = ds_Sv["ping_time"].values
    coords = {"channel": channels, "time1": pings}
    shape = (len(channels), len(pings))
    return {
        "sound_speed": xr.DataArray(
            np.full(shape, sound_speed), dims=("channel", "time1"), coords=coords
        ),
        "sound_absorption": xr.DataArray(
            np.broadcast_to(np.asarray(absorption)[:, None], shape).copy(),
            dims=("channel", "time1"),
            coords=coords,
        ),
    }


@pytest.mark.parametrize(
    ("fixture", "waveform_mode", "encode_mode"),
    [
        ("ed_multiplexed_cw", "CW", "complex"),
        ("ed_mixed_fm", "FM", "complex"),
        ("ed_mixed_fm", "CW", "power"),
    ],
)
def test_env_params_per_channel_and_ping(request, fixture, waveform_mode, encode_mode):
    """Per-ping env_params with a channel coordinate give the same Sv as per-channel ones.

    Calibration runs per (channel, filter settings) slice, so the channel coordinate
    of the env_params must be aligned to each single-channel slice.
    """
    ed = request.getfixturevalue(fixture)
    ref = ep.calibrate.compute_Sv(ed, waveform_mode=waveform_mode, encode_mode=encode_mode)
    channels = ref["channel"].values
    absorption = 0.01 + 0.005 * np.arange(len(channels))
    per_channel = {
        "sound_speed": 1495.0,
        "sound_absorption": xr.DataArray(absorption, dims="channel", coords={"channel": channels}),
    }
    expected = ep.calibrate.compute_Sv(
        ed, waveform_mode=waveform_mode, encode_mode=encode_mode, env_params=per_channel
    )
    actual = ep.calibrate.compute_Sv(
        ed,
        waveform_mode=waveform_mode,
        encode_mode=encode_mode,
        env_params=_env_per_channel_and_ping(ref, 1495.0, absorption),
    )
    # Compare in the linear domain with a -120 dB floor: at the sample where the TVG
    # range crosses zero, Sv is float residue (about -140 to -200 dB) and its log
    # depends on the order of operations.
    np.testing.assert_allclose(
        10 ** (actual["Sv"].values / 10),
        10 ** (expected["Sv"].values / 10),
        rtol=1e-5,
        atol=1e-12,
        equal_nan=True,
    )
    # and the values were used: Sv differs from the file's own environment
    assert not np.allclose(
        actual["Sv"].values, ref["Sv"].values, equal_nan=True
    ), "env_params had no effect"
