# Linear-aerospike schlieren analysis

Analysis code for the M.S. thesis

> Bhavana, "Design, Characterization, and Analysis of a Modular Cold-Flow Truncated Linear-Aerospike Test
> Apparatus," M.S. Thesis, Department of Aerospace Engineering, San Diego State University, San Diego, CA, 2027.

Advisor: Gustaaf B. Jacobs, Computational Physics Lab, San Diego State University.

The thesis describes a cold-flow test apparatus for truncated linear-aerospike nozzles, fed by a nitrogen
blowdown supply and imaged by a Z-type schlieren system. This repository holds the Python scripts that reduce
the schlieren records and the supply measurements to the numbers and figures of the results chapter
(Appendix B of the thesis lists the same scripts).

## What is here

| Script | What it does |
|---|---|
| `schlieren/final_runs.py` | Settings of every record (session, image scale, geometry marks, flow window) and the shear-layer vortex-spacing estimator: RMS-weighted sampling path, wavelength-adaptive detrend, frame-ensemble autocorrelation, windowed spectral cross-check. |
| `schlieren/e4_all.py` | Plume-boundary extraction on the background-subtracted mean field: per-column band peaks, half-peak outer edges, straight-line boundary fits, and the edge-level sensitivity sweep. |
| `schlieren/synth_estimator_check.py` | Synthetic validation of the spacing estimator on sequences with a prescribed wavelength. |
| `schlieren/obs_grid.py` | Grid of background-subtracted mean fields across the production records. |
| `schlieren/edge_steps_figure.py`, `schlieren/extraction_defs.py` | Process figures drawn from the outputs of the two extraction scripts. |
| `schlieren/audio_screech_figure.py` | Audio-track reduction: run timing from the sound envelope and Welch spectra of the flow-on and pre-flow intervals. |
| `supply/tank_decay_survey_202607.py` | Tank-decay survey: delivered mass flow of each run from the drop in cylinder pressure, between the isothermal and adiabatic limits. |
| `supply/seat_area_figure.py` | Effective regulator seat area of every survey run against the seat area the design mass flow requires. |

Each `schlieren/MVI_nnnn` folder belongs to one production schlieren record and holds its settings
(`geometry_marks.json`, `strip_cfg.json`, `throat_strip_cfg.json`) and the frozen results the thesis quotes
(`e4_results.json`, and `B_results.json` where present). The records are:

| Model in the thesis | Name in the code | Records |
|---|---|---|
| AR low | A | MVI_1710, 1712, 1714, 1717, 1719, 1722 |
| AR medium | B | MVI_1640, 1641, 1643, 1644, 1647, 1648 |
| AR high | C | MVI_1699, 1701, 1704 |

`supply/tank_decay_survey_202607_data.csv` is the run-by-run survey record (regulator setpoint, gauge readings,
flow interval) and `supply/tank_decay_survey_202607_results.csv` the reduced mass flows.

## What is not here

The schlieren videos and the frame sequences extracted from them are not in this repository (they are about
90 GB). The supply scripts run as they are. The schlieren scripts need the frames of the record they are asked
for, in this layout:

```
schlieren/frames/mvi1701_frames/f0001.png, f0002.png, ...   grayscale frames of record MVI_1701
schlieren/raw_video/MVI_1701.mov                             camera file, used by the audio script only
```

Without the frames, the frozen result files in the `MVI_nnnn` folders are still the values reported in the
thesis.

## Running

Python 3.10 or later with the packages in `requirements.txt`; the audio script also calls `ffmpeg`.

```
pip install -r requirements.txt

cd supply
python tank_decay_survey_202607.py        # reads the data CSV, writes the results CSV and two figures
python seat_area_figure.py

cd ../schlieren
python synth_estimator_check.py           # needs no data
python e4_all.py 1701                     # plume-boundary angles of record MVI_1701
python final_runs.py 1701                 # vortex spacing of record MVI_1701
```

With no record number, `e4_all.py` and `final_runs.py` process every record in the registry.

## License

MIT, see `LICENSE`. If you use the code, please cite the thesis above.
