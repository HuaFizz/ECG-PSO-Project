# ECG-PSO-Project
PSO-based ECG denoising with automatic Butterworth filter calibration and independent-record evaluation.
# Automated ECG Filter Calibration Using Particle Swarm Optimization

This project uses particle swarm optimization (PSO) to tune the cutoff frequencies of a Butterworth bandpass filter by minimizing average normalized mean squared error (NMSE) on a calibration set. The selected parameters are then frozen and evaluated on independent ECG records. Comparisons include a fixed filter, grid search, and random search.

## Data Sources

- [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/): reference ECG recordings.
- [MIT-BIH Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/): baseline wander (`bw`), muscle artifacts (`ma`), and electrode motion artifacts (`em`).

Raw data are not distributed with the code. Reference ECG recordings may contain existing artifacts and are not perfectly noise-free ground truth.

## Installation and Usage

Run the following commands from the project root using Python 3.11 or 3.12. A CPU is sufficient.

```bash
conda create -n ecg_pso python=3.11 -y
conda activate ecg_pso
python -m pip install -r requirements.txt
```

Download the required data, or import existing local databases:

```bash
python download_sample_data.py --profile formal
```

```bash
python prepare_data.py --mitdb-source "path/to/mitdb" --nstdb-source "path/to/nstdb"
```

Run the demo experiment and launch the interactive interface:

```bash
python run_project.py check --config configs/demo.json
python run_project.py run --config configs/demo.json
python -m streamlit run app.py
```

Run the full experiment:

```bash
python run_project.py check --config configs/formal.json
python run_project.py calibrate --config configs/formal.json
python run_project.py evaluate --config configs/formal.json
```

Recalibrate after changing the configuration or computational code. Particle trajectories shown in the interface replay saved optimization states.

## Method and Experimental Design

Each PSO particle represents the low and high cutoff frequencies, with search ranges of 0.3–1.5 Hz and 20–100 Hz, respectively. The project uses a Butterworth bandpass filter with offline forward–backward filtering via `sosfiltfilt`. The fixed-filter baseline uses a 0.5–40 Hz passband.

| Setting | Demo | Formal |
|---|---|---|
| Calibration / test records | 1 / 1 | 4 / 4 |
| Experimental conditions per split | 27 | 144 |
| Objective evaluations per search method | 400 | 900 |
| Input SNR | 0, 6, 12 dB | 0, 6, 12 dB |

The calibration and test sets use different ECG records and separate time ranges of the noise recordings. Each segment contains 30 seconds of data, with only the central 10 seconds evaluated. PSO searches for a single global cutoff pair using only the calibration set, and the pair remains frozen during testing. The primary metric is mean NMSE, aggregated with equal weighting across ECG records. SNR, PRD, and RMSE are also reported.

## Project Structure

- `ecg_pso/`: data processing, filtering, PSO, and evaluation modules.
- `configs/`: experiment configurations.
- `run_project.py`: experiment entry point.
- `app.py`: Streamlit interactive interface.
- `notebooks/`: algorithm demonstration notebooks.
- `results/`: evaluation metrics, convergence curves, and waveform plots.

## Results and Limitations

PSO reduced calibration error, but its overall performance on the current independent test set did not surpass the fixed filter. This project is an offline signal-processing research prototype and does not provide clinical diagnosis or online adaptive noise identification.

## References

- The core PSO loop was adapted from the teaching example `Tutorial5_SwarmIntelligence.ipynb` (Task 2).
- Moody and Mark, MIT-BIH Arrhythmia Database, PhysioNet. DOI: 10.13026/C2F305.
- Moody et al., “A noise stress test for arrhythmia detectors,” Computers in Cardiology, 1984.
- [SciPy signal processing documentation](https://docs.scipy.org/doc/scipy/reference/signal.html).
- Azzouz et al., “An efficient ECG signals denoising technique based on the combination of particle swarm optimisation and wavelet transform,” Heliyon, 2024. DOI: 10.1016/j.heliyon.2024.e26171.
