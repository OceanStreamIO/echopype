# OceanStream fork of echopype: status against upstream

| | |
|---|---|
| Fork | `OceanStreamIO/echopype`, branch `oceanstream-integration` |
| Base | `echostack-org/echopype` `main` at `2a9f2860` (2026-11-26) |
| Distribution | `oceanstream-echopype` on PyPI, released with `make release-prepare` and `make release-publish` (`make release-status` shows the state); the fork-only `Makefile` and `scripts/release.py` stay out of the sdist |
| Python | `>=3.12,<3.15` (upstream requires 3.13; nothing in the code needs it, and MareNostrum 5 modules stop at 3.12) |
| Test baseline | 2026-12-06, Python 3.12 (numpy 2.5, xarray 2026.9, pandas 3.1, zarr 3.4), suites `calibrate`, `convert`, `commongrid`, `consolidate`, `echodata`, `clean`: 647 passed, 14 skipped, 32 xfailed; 183 not run here (they need the MinIO and HTTP test services of upstream CI) |

The branch was rebuilt on upstream `main` on 2026-12-06 to get upstream's handling of EK80 files that mix CW and FM pings (#1508): conversion writes power, complex CW and complex FM samples into separate beam groups, labelled by `Sonar/waveform_encode_descr`, and `compute_Sv` picks the group for the requested `waveform_mode` and `encode_mode`. The fork commits were reapplied on branch `oceanstream-fm`, which merge `ad9d2be0` brought into `oceanstream-integration` with its files unchanged. The branch as it was before (split from upstream on 2026-03-17, released as 0.11.1a3), with the CUDA and PingAccumulator code, is kept on `backup/cuda-pingaccumulator`.

## Commits carried on top of upstream

| Commit | Change | From the 0.11.1a3 branch | Upstream candidate |
|---|---|---|---|
| `703bc4f6` | Packaging as `oceanstream-echopype`, Python 3.12 floor, fork docs | setup.cfg name, dc9e9761 | no |
| `01bff339` | `to_zarr`/`to_netcdf` write every group in one DataTree call; `EchoData.tree` property; zero-length dimensions | a9bc6843, 66dfd488, 0d60333f (convert part) | yes: upstream saves only `Beam_group1` and `Beam_group2`, so a file with power, complex CW and complex FM groups loses one on save |
| `1a6a3198` | Measured `sound_speed` / `sound_absorption` in the Environment group (from CTD casts) take precedence over the formulas | f3dab3c7 | maybe |
| `658f1acc` | NASC: reduced positions fall back with a warning, distance joins on `ping_time`, `distance_max` attribute, `frequency_nominal` drops a conflicting `ping_time` coordinate | 0a33d234, d1a8fd96 (on top of upstream #1698) | yes, small |
| `7b937d8f` | MVBS/NASC: lat/lon on `(channel, ping_time)` collapsed to 1-D | 2e96a51a (without its flox pin) | yes |
| `1f21b875` | `open_converted` tolerates a missing `Platform/NMEA` group; local `.zarr` paths are not wrapped in `fsspec.get_mapper` (zarr 3) | 2644365c | yes |
| `85593fd8` | `downsample_upsample_along_depth` uses `<range_var>_bins`; `EchoData.from_file` accepts a store | e6630c35 (without the logging part) | yes |
| `87088f4e` | EK80 complex Sv counts the beam sectors that carry data: a single-beam channel stored next to split-beam ones was multiplied by the padded count (+4.8 dB) | c93006b3 (CPU part) | yes: the bug is in upstream `main` |
| `a4de40ae` | Network tests on NOAA files: mixed CW/FM (EX1903L2), multiplexed CW (RR2205), per-ping `env_params` | 568876e3 (its case, as a conversion test) | yes, if upstream accepts network tests |
| `0db7c7db` | `RawSimradFile.peek()` reads a RAW3 datagram's channel id (it raised `'tuple' object has no attribute 'strip'`), so the parser can skip past a corrupt datagram instead of failing (0.11.1a5) | none (found on EX1903L2) | yes: the bug is in upstream `main` |

## Dropped from the 0.11.1a3 branch

Already upstream, or made obsolete by #1508: e7a776b4, c3744940, 6ac03b66, 623ef158, 9197d196, 0d60333f (coding and set_groups_base parts), 55165f73, 406a66d5, 568876e3 (upstream removed `_get_chan_dict`; multiplexed CW channels are calibrated correctly by upstream, see the RR2205 test).

## Kept on `backup/cuda-pingaccumulator`, not ported

CUDA calibration and pulse compression (14c9e3b1, 13fa6694) and `PingAccumulator` (c05cf22a, 21d9fbbf, eb15f135, 4a7fa285, 3fefa7ed).

## Behaviour that differs from 0.11.1a3

- **WBT power data, effective pulse duration (upstream #1621).** 0.11.1a3 used `transmit_duration_nominal` in the Sv equation for all power channels. Upstream computes `tau_effective` from the transmit signal for WBT channels (GPT channels keep the nominal duration) and validates the result against Matecho and pyEcholab to about 5 mdB. On the EX1903L2 70 kHz WBT channel at 2.048 ms, `tau_effective` is 1.849 ms, which raises Sv by 0.44 dB. Upstream's value is kept (decided 2026-12-06).
- **Mixed GPT + WBT power groups.** When a power beam group holds both GPT and WBT channels, upstream's `tau_effective` calculation fails for the whole group (`ValueError('v cannot be empty')`, from the GPT channels' missing filter coefficients) and falls back to the nominal duration for every channel, with a `RuntimeWarning`. A WBT channel therefore gets a different Sv depending on whether it shares its group with GPT channels. Not changed here.
- **File layouts.** Files with different beam-group layouts (for example all-CW and mixed CW/FM files of the same day) cannot be combined with `combine_echodata` (deprecated upstream); compute Sv per file and join afterwards.

## Open points to raise upstream

- Saving EchoData with three beam groups (fixed here in `01bff339`).
- Sector count for NaN-padded single-beam channels (fixed here in `87088f4e`).
- `peek()` on RAW3 datagrams while resyncing after a corrupt datagram (fixed here in `0db7c7db`).
- FMD pings are dropped during conversion without a warning.
- `tau_effective` fallback is all-or-nothing per power group (see above).
- `range_mod_TVG_EK`: GPT channels in EK80 files get both the EK80 offset (`c * tau / 4`) and the EK60 two-sample offset. To check against pyEcholab before reporting; 0.11.1a3 does the same, so it does not change our numbers.
- `Sonar/transducer_name` is `ES18` for all four channels of the EX1903L2 files (18 kHz GPT, 70 kHz WBT, 120 and 200 kHz GPT).
- `echopype/tests/conftest.py` fetches `ts_spectrum_example_data.zip`, which the `v0.11.1a2` data release does not have (it has `ts_spectrum_test_data.zip`); the 404 stops the loop before `bi500_test_data.zip`.
