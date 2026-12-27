# DIB droplet tracking and osmotic water permeability analysis

<img width="1500" height="521" alt="image" src="https://github.com/user-attachments/assets/d9dab819-a836-4758-af24-1c8221b043aa" />

<img src="assets/Pytorch_convol_processed_10x.gif" width="480" alt="PyTorch convolution 10x speed">

Two Jupyter notebooks for tracking volume change of a pair of droplets in a DIB (droplet interface bilayer ) with an imposed osmotic gradient. Time-lapse TIFF images are processed with imaging analysis and osmotic water permeability is estimated from volume change versus time.

**Author:** Yu Cheng  
**Development environment:** Imperial College London HPC JupyterLab

## Project contents

The intended repository layout includes an example TIFF and representative tracking outputs:

```text
.
├── README.md
├── Image_analysis.ipynb
├── Osmotic permeability calculation.ipynb
├── data/
│   └── example.tif
└── outputs/
    ├── DSA_df_example_conv.pkl
    ├── DSA_df_example_hough_refined.pkl
    ├── DSA_df_example_hough_unrefined.pkl
    ├── Hough_processed_refined.mp4
    ├── Hough_processed_unrefined.mp4
    └── Pytorch_convol_processed.mp4
└── assets/
```

`data/example.tif` is the example input stack to be included with the repository. `outputs/` contains representative pandas tracking tables and videos for the same dataset, including refined and unrefined Hough results for comparison. These filenames reflect the planned example contents; some baseline outputs require separate export rather than being generated automatically by the current default run.

## Methods

### Image analysis

The tracking notebook compares two initial circle detectors on the same frames and radius range:
<img width="1630" height="1086" alt="image" src="https://github.com/user-attachments/assets/9be558ff-71ab-4817-9110-aca1d97bae52" />

| Method | Initial detection | Subsequent processing | Execution |
|---|---|---|---|
| Hough | Canny edges and circular Hough voting | Automatic robust circle fitting on the exposed boundary, temporal guidance, and Hough recovery if local fitting fails | CPU |
| PyTorch_convol | Fixed ring-filter convolution of the image-gradient magnitude | Per-frame centre/radius optimisation, followed by temporal label correction | CUDA GPU when available; CPU fallback |

**PyTorch_convol uses fixed filters, not a trained neural network.**

The automatic CPU Hough tracker excludes contact-facing arcs. Positive outward radial gradients select the dark-rim-to-bright-exterior transition; previous accepted circles guide the local search. Candidate pairs are rejected when exposed-boundary support or fit quality is insufficient. Failed frames remain missing; there is no interpolation or smoothing.

The initial Hough detections in `hough_results` are retained as a baseline. Processed Hough tracks are generated independently by `track_hough_cpu`.
<img width="1687" height="1125" alt="image" src="https://github.com/user-attachments/assets/6a979140-5e30-4f3d-96d6-65c917b49b10" />


Detector agreement is not accuracy against ground truth. Boundary alignment and droplet identity require visual inspection. Recovery after a detection gap does not guarantee identity continuity.

### Permeability analysis

The second notebook loads a selected tracking table and reuses `OsmoticWaterPermeabilityCalculation` to calculate droplet volumes, interface area, and linearised permeability fits.

The geometry assumes spherical-cap droplets and a flat circular interface. Both droplets retain the larger spherical caps, consistent with the experimental configurations for which this workflow was developed. Smaller-cap configurations, associated with DIB collapse in the author's experiments, require a customised volume calculation.

The fit regresses normalised volume squared against elapsed time with a free intercept. Permeability magnitude is calculated from the absolute fitted slope, initial volume, mean positive interface area over the fitting range, water molar volume, and effective osmotic concentration.

Permeability is reported as a non-negative magnitude labelled **swelling** or **shrinking**. Signed slopes and signed permeability estimates are retained for traceability. This reporting convention does not establish that the same driving-force model applies to every swelling or shrinking configuration.

Using mean interface area is an approximation when area varies with time. Step 2 plots area versus time and reports its mean, temporal SD, CV, and minimum–maximum range. These describe temporal variation, not measurement uncertainty or replicate variability. The fitting plots show data points and fitted lines without window-based error bars.

## Dependencies and setup

Required packages:

- NumPy, pandas, and SciPy
- scikit-image and tifffile
- Matplotlib and IPython
- PyTorch
- imageio-ffmpeg
- JupyterLab for interactive execution

For a new environment, a basic installation is:

```bash
python -m pip install jupyterlab numpy pandas scipy scikit-image tifffile matplotlib ipython imageio-ffmpeg
```

Install PyTorch separately using a build compatible with the intended CPU or CUDA environment. This repository currently does not pin package versions; the tracking notebook prints installed versions, the Python executable, CUDA availability, and the selected FFmpeg executable.

On HPC, use the institution's supported environment and select its kernel in JupyterLab. Request a GPU allocation before launching the notebook if CUDA acceleration is intended. Accessing a GPU node alone does not move scikit-image Hough computations onto the GPU.

MP4 export uses FFmpeg resolved through `imageio_ffmpeg.get_ffmpeg_exe()`. The notebook sets Matplotlib's FFmpeg path and checks writer availability. On an offline HPC system, the executable must already be available to imageio-ffmpeg or configured locally.


## Run the tracking notebook

Open `Image_analysis.ipynb` and run its cells from top to bottom.

### Configuration

- `INPUT_TIFF`: path to the input TIFF stack.
- `FRAME_IDX`: zero-based frame for the single-frame visual test.
- `NORMALISE`: per-frame normalisation; `minmax` is the default.
- `RADII`: candidate radii in pixels; the supplied range is 80 through 148 with a step of 2.
- `DEVICE`: CUDA if available, otherwise CPU.
- `DETECTOR`: single-frame detector selection, currently assigned in the single-frame running cell. It does not restrict the later both-detector comparison.
- `START`, `END`: absolute zero-based frame range, with the end excluded. `END = None` searches to the end of the stack.
- `SEARCH_BATCH_SIZE`: convolution search batch size; the supplied value is 8.

The TIFF loader expects a grayscale image or a time series shaped as `[T, H, W]`. It also converts time-series RGB/RGBA data shaped as `[T, H, W, C]` to grayscale. Other axis layouts should be converted before loading.

### Execution order

1. Check dependencies and configure the input.
2. Inspect the single-frame detection plot and optimise the guessed radii range.
3. Run both initial detectors and compare detection counts, centre/radius agreement, and timing.
4. Inspect the two separate initial animations.
5. Define and run the combined refinement section.
6. Apply the identity-processing steps described above.
7. Inspect the separate processed animations and export MP4 files.
8. Set `TRACK_SOURCE` to `hough` or `conv`, convert the selected tracks to `DSA_df`, and save it.

The convolution refinement defaults are batch size 16, 150 iterations, learning rate 0.5, and 120 circumference samples. CPU Hough support, radial-search, movement-bound, and edge thresholds are pixel-based starting settings and should be checked for each imaging setup.

### Outputs

| File | Contents |
|---|---|
| `outputs/Hough_processed_refined.mp4` | Processed automatic CPU Hough tracks |
| `outputs/Pytorch_convol_processed.mp4` | Processed PyTorch tracks |
| `outputs/DSA_df_<dataset>_<source>.pkl` | Selected pandas tracking table and metadata |

Set `dfname` to identify the dataset. The supplied value is `example`. Reusing the same dataset/source label or MP4 filename overwrites that output.

The table contains `Frame`, `Center1`, `Center2`, `R1`, and `R2`. Centres are tuples of pixel coordinates; radii are in pixels. Missing-circle rows are excluded, while original absolute frame numbers are retained. Pickle preserves column types, the pandas index, and attributes such as source detector and input filename. Load only trusted pickle files.

Notebook previews use every fourth frame at 15 fps and 100 DPI. MP4 exports currently use every frame at 1 fps and 300 DPI. Playback speed is independent of acquisition timing. The previews retain JavaScript playback buttons and sliders; MP4 files use ordinary video-player controls.

## Run the permeability notebook

Open `Osmotic permeability calculation.ipynb` and run its cells in order.

1. Set `INPUT_PKL` to the exported tracking-table path and load it.
2. Confirm `PIXELS_PER_MM` and `FRAME_INTERVAL_MIN`.
3. Run the original class definition and Step 2 volume/area plots.
4. Inspect individual and total volumes, interface-area variation, and zero or invalid interface areas.
5. Choose an approximately linear fitting region and confirm the osmotic concentration.
6. Run Step 3 to display fits and the permeability summary.

`AREA_START_IDX`, `AREA_END_IDX`, `FIT_START_IDX`, and `FIT_END_IDX` select **retained table rows**, not absolute TIFF frame numbers. End indices are excluded. Match the area-reporting range to the fitting range when assessing the mean-area approximation.

Time is calculated from original `Frame` values relative to the first retained frame. Missing detections therefore do not compress elapsed time. Volume normalisation also uses the first retained frame, even when the fit begins later.

Current concentration settings are `C0_MOL_PER_L = 0.2` and `WATER_MOLAR_VOLUME_L_PER_MOL = 18e-3`. Confirm that the concentration represents the effective osmotic driving force required by the model; any salt dissociation assumption must match the experiment.


Units are:

| Quantity | Unit |
|---|---|
| Centre and radius in the tracking table | pixels |
| Interface area | mm² |
| Droplet volume | µL, equivalent to mm³ |
| Elapsed time | minutes |
| Reported permeability | µm/s and cm/s |

Step 2 creates `geometry_df` and `area_summary`. Step 3 creates `results` and `permeability_summary`. The supplied execution cell uses `save_path=None`, so these analysis results are not automatically saved to disk.

## Reproducibility and release notes

The reviewed notebooks pass notebook-structure validation and Python syntax checks. Synthetic checks covered automatic CPU Hough initialisation/local tracking, missing-circle PyTorch refinement, swap correction, tracking-table pickle round-tripping, frame-based timing, and permeability magnitude/direction reporting.

These checks do not establish real-image accuracy, a successful full fresh-kernel run, GPU performance, or MP4 export in another environment. Before release, run both notebooks from restarted kernels with an approved representative dataset and record package versions.

Keep private data and large generated outputs out of Git unless explicitly intended. Clear embedded animation outputs before committing; exported MP4 examples can be distributed separately where authorised. Check that attached diagrams are approved for redistribution.

Thesis-related or unpublished material should only be made public after the required supervisor/institutional disclosure approval. A private repository can be used while that approval is pending.

No software licence is included in the archive. Add an approved licence before describing the project as open source. Scientific references included in the analysis notebook should be checked against the source publications; no publication DOI or citation for this project is supplied here.
