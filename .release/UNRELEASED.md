# Unreleased Changes

> This file tracks all changes since the last stable release.
> Updated by whoever makes a change, on whatever machine.
> Synced via git so all sessions (Mac, Linux, etc.) see the same state.
>
> When ready to release, run: `python .release/release.py <version>`
> That script uses this file to build the CHANGELOG entry, bumps versions
> everywhere, and resets this file for the next cycle.

## Changes

- **stability: ANCOVA fits use pystatistics' `vcov`.** `stability/_ancova.py::fit_lines`
  now fits each Q1E model with `pystatistics.regression.fit` (CPU) and takes the
  coefficient covariance from `.vcov` (s²(XᵀX)⁻¹, added in pystatistics 8.1)
  instead of inverting its own QR factor. Estimability and df checks stay here,
  so error messages are unchanged. Requires `pystatistics>=8.1` (floor raised
  from 5.1).
