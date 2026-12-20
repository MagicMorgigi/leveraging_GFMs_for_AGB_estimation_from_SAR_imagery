# Leveraging Geospatial Foundation Models for Biomass Estimation from SAR Imagery

Code to reproduce the experiments and results of the master's thesis of the same title
(Felix Morgalla, TU Berlin, 2026). The thesis estimates aboveground biomass (AGB) from Sentinel-1
SAR imagery of the BioMassters dataset. It compares a U-Net baseline with the geospatial
foundation model AnySat, whose frozen features are passed to a linear probe (LP) or an MLP head,
for 100 %, 10 %, 5 % and 1 % of the training data.

- Code (all versions): https://doi.org/10.5281/zenodo.25454965
- Code (version 1.0.0): https://doi.org/10.5281/zenodo.25454966
- Data (curated BioMassters archives): https://doi.org/10.5281/zenodo.24939263
- Checkpoints of all 18 runs: https://doi.org/10.5281/zenodo.25017342
- Notebook that runs all steps: [notebooks/reproduce.ipynb](notebooks/reproduce.ipynb)

## Step by step

This guide leads through the reproduction from the start. It only assumes that you can open a
terminal and paste commands into it (PowerShell or Command Prompt on Windows, Terminal on macOS
and Linux). Which steps need which hardware is summarized under
[System requirements](#system-requirements).

### 1 Install Python 3.13

- Windows: install the Python install manager (from python.org/downloads or the Microsoft Store),
  then run `py install 3.13`. If the install manager asks questions on its first start, allow
  paths longer than 260 characters, since PyTorch installs files with long paths. Adding its
  commands directory to PATH and installing the latest Python version are not needed.
- macOS: use the installer from python.org/downloads.
- Linux: use the package manager of your distribution if it offers Python 3.13, otherwise see
  python.org/downloads.

### 2 Get the code

With Git:

```bash
git clone https://github.com/MagicMorgigi/leveraging_GFMs_for_AGB_estimation_from_SAR_imagery.git
cd leveraging_GFMs_for_AGB_estimation_from_SAR_imagery
```

On Windows, Smart App Control can block Git for Windows when it connects to GitHub. Then use the
ZIP file.

Without Git, open the repository on GitHub and choose Code, then Download ZIP. A fixed version,
for example the one cited by its DOI, is on the Releases page as Source code (zip). Unzip the
file. Extract All in the Windows File Explorer puts the files into a folder of the same name
inside the extracted folder. Open a terminal in the folder that contains `README.md`. On Windows
11 you can right-click inside that folder in File Explorer and open it in Terminal. Otherwise
change to the folder with `cd` followed by its path.

Run all further commands in this folder.

### 3 Create a virtual environment

The virtual environment keeps the packages of this repository apart from other Python
installations. On Linux and macOS:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

On Windows (PowerShell or Command Prompt):

```
py -3.13 -m venv .venv
.venv\Scripts\activate
```

If PowerShell does not allow the activation script to run, allow scripts for the current user
with `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` or use the Command
Prompt.

The prompt then starts with `(.venv)`. In every new terminal, activate the environment again (the
second of the two lines above).

### 4 Install PyTorch, the other dependencies and the package

PyTorch 2.11.0, as in the thesis:

```bash
# Linux with an NVIDIA GPU (CUDA 12.8)
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
# Linux without a GPU
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
# Windows, macOS (Apple silicon)
pip install torch==2.11.0
```

The other dependencies and the package:

```bash
pip install -r environment/requirements.txt
pip install -e .
```

Only on Linux with an NVIDIA GPU: the AnySat runs use FlashAttention 2. The thesis used a
community build of flash-attention 2.8.3 (github.com/lesj0610/flash-attention, release
v2.8.3-cu12-torch2.11). A copy is in the Zenodo record of the checkpoints, together with its
licenses. pip checks the SHA-256 at the end of the address:

```bash
pip install --no-deps "https://zenodo.org/records/25017342/files/flash_attn-2.8.3+cu12torch2.11cxx11abiTRUE-cp313-cp313-linux_x86_64.whl?download=1#sha256=e0e889d708ae8a2af2b8a6cd6f6b45a8c32182cee68940685797f1cc239bef39"
```

The package provides the command `gfm-agb`. Each step of the reproduction is one of its commands,
for example `gfm-agb tables`. `gfm-agb --help` lists all commands, and `gfm-agb <command> --help`
explains the options of one command. `gfm-agb` is available while the virtual environment is
active.

If Windows blocks a program of the environment, run it through Python instead: `python -m pip ...`
instead of `pip ...` and `python -m gfm_agb ...` instead of `gfm-agb ...`. Smart App Control, for
example, can block `pip.exe` or `gfm-agb.exe`. The message then names a Device Guard or
Application Control policy.

If pip reports on Windows that Windows Long Path support is not enabled, run
`py install --configure`, allow long paths and run the installation again.

### 5 Check the computer

```bash
gfm-agb env check
```

The command compares the computer with the environment of the thesis and checks the GPU and
FlashAttention. With a supported NVIDIA GPU set up as in step 4, it ends with
`All runs: all requirements met.` Without one, it ends with `All runs: requirements not met.` and
lists what is missing. Step 6 works on every computer.

### 6 Results without a GPU

```bash
gfm-agb runs list
gfm-agb tables
gfm-agb curves
gfm-agb data fetch train-100 val test --labels-only
gfm-agb figure 3.3
```

Tables and figures go to `outputs/`. Every command that writes results takes another folder with
`--output-dir`. `gfm-agb figure 3.3` also compares its statistics with the thesis. The data come
from Zenodo. If a download stops, run the same command again. It continues where it stopped.

### 7 Evaluation and its figures

Download the test set:

```bash
gfm-agb data fetch test
```

With an NVIDIA GPU (a Linux computer or a node of a GPU cluster, with step 5 reporting all
requirements met), download the checkpoints of all runs, evaluate them and create the figures:

```bash
gfm-agb models fetch --all
gfm-agb evaluate --all
gfm-agb figure 4.1
gfm-agb figure 4.2
gfm-agb figure 4.3
gfm-agb figure 4.4
```

`gfm-agb evaluate` compares every test metric with the stored one and prints the difference. If
it writes to another folder with `--output-dir`, pass the same folder to `gfm-agb figure 4.4` and
`gfm-agb density` with `--evaluation-dir`. On a cluster, run the `fetch` commands where internet
access is available (for example on the login node) and the other commands as jobs of the cluster
(see its documentation).

Without a GPU, download only the checkpoints you need and add `--allow-fallback`. The commands
then compute in fp32 on the CPU and note this in their outputs. This is practical for the U-Net
runs, for example:

```bash
gfm-agb models fetch --run unet_100 unet_10 unet_5 unet_1
gfm-agb evaluate --run unet_100 --allow-fallback
gfm-agb figure 4.1 --allow-fallback
```

The LP and MLP runs use AnySat and are very slow on a CPU. Fig. 4.4 needs the evaluation of all 12
of its runs and about 13.6 GB of RAM. Without a GPU of your own, use Google Colab (below).

### 8 Training

With an NVIDIA GPU:

```bash
gfm-agb data fetch train-100 val test
gfm-agb train --run unet_100
```

`gfm-agb train --all` trains all 18 runs and needs all archives (`gfm-agb data fetch all`).
Training takes long, in particular for the AnySat runs (see Tab. 4.6 of the thesis). An
interrupted run continues with `--resume`. On a CPU, training is possible with `--allow-fallback`
but not practical.

The notebook [notebooks/reproduce.ipynb](notebooks/reproduce.ipynb) runs steps 5 to 8 one after
the other. On your own computer, open it with `pip install notebook` and
`python -m notebook notebooks/reproduce.ipynb`. Its sections 3 to 5 need a GPU.

### Google Colab

Colab provides a GPU without a computer of your own. Open colab.research.google.com, create a
notebook and choose a GPU runtime with an A100 or L4 (Runtime, Change runtime type).
FlashAttention does not run on the T4. Then run in a cell:

```
!git clone https://github.com/MagicMorgigi/leveraging_GFMs_for_AGB_estimation_from_SAR_imagery.git
%cd leveraging_GFMs_for_AGB_estimation_from_SAR_imagery
!pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
!pip install -r environment/requirements.txt
!pip install -e .
!pip install --no-deps "https://zenodo.org/records/25017342/files/flash_attn-2.8.3+cu12torch2.11cxx11abiTRUE-cp313-cp313-linux_x86_64.whl?download=1#sha256=e0e889d708ae8a2af2b8a6cd6f6b45a8c32182cee68940685797f1cc239bef39"
!gfm-agb env check
```

Then run the commands of steps 6 to 8 with `!` in front, for example `!gfm-agb evaluate --all`.

- pip may report conflicts with packages that Colab installs in advance (for example
  torchvision or RAPIDS). This repository does not use them.
- Right after the installation, `import gfm_agb` in the running session can fail until the
  session is restarted. The `!gfm-agb` commands are not affected.
- The disk of a Colab session is emptied when it ends. To keep results, pass `--output-dir` with
  a folder on Google Drive.

## System requirements

- The code runs on Linux, Windows and macOS with Python 3.13.
- Evaluation and training as in the thesis need Linux x86_64, an NVIDIA GPU of the Ampere, Ada or
  Hopper generation with CUDA 12 and, for the AnySat runs, the FlashAttention wheel above.
- Without these, the commands stop with a hint. With `--allow-fallback` they run anyway and note
  the deviation in their outputs: a PyTorch replica of FlashAttention, or the CPU in fp32 (very
  slow).
- GPU memory: the thesis used an NVIDIA A100 with 40 GB. Evaluation and U-Net training were also
  checked on an NVIDIA L4 with 24 GB, AnySat training only on the A100.
- Memory: evaluating the runs of Fig. 4.4 needs about 13.6 GB of RAM (measured: 13.4 GB for a U-Net
  run, 13.6 GB for the AnySat runs).
- Disk space: see the sizes below. `gfm-agb evaluate` also saves the predictions of the 12 runs of
  Fig. 4.4 (727 MB per run).

## Data and checkpoints

Only `gfm-agb data fetch` and `gfm-agb models fetch` download files. Run them where internet
access is available (for example on the login node of a cluster). All other commands then work
offline. Without any internet access, copy the folder `data/` from another computer.

What each command needs:

| Command | Needs | Download with |
|---|---|---|
| `gfm-agb tables`, `gfm-agb curves`, `gfm-agb runs` | nothing (stored results in `results/`) | |
| `gfm-agb figure 3.3` | labels of train-100, val and test | `gfm-agb data fetch train-100 val test --labels-only` |
| `gfm-agb tiles preview` | labels of test | `gfm-agb data fetch test --labels-only` |
| `gfm-agb evaluate --run RUN_ID ...` | test set, checkpoints of these runs | `gfm-agb data fetch test`, `gfm-agb models fetch --run RUN_ID ...` |
| `gfm-agb evaluate --all` | test set, all checkpoints | `gfm-agb data fetch test`, `gfm-agb models fetch --all` |
| `gfm-agb evaluate --with-val` | also the val set | `gfm-agb data fetch val` |
| `gfm-agb figure 4.1` (4.2, 4.3) | test set, checkpoints of the four U-Net (LP, MLP) runs | `gfm-agb data fetch test`, `gfm-agb models fetch --run unet_100 unet_10 unet_5 unet_1` (`lp_...`, `mlp_...`) |
| `gfm-agb agb-maps` | test set, checkpoints of the runs shown | `gfm-agb data fetch test`, `gfm-agb models fetch --run RUN_ID ...` |
| `gfm-agb figure 4.4` | predictions of its 12 runs, labels of test | `gfm-agb evaluate --all` |
| `gfm-agb density` | predictions of the run shown, labels of test | `gfm-agb evaluate --run RUN_ID` (for example `unet_100` for `--model unet --volume 100`) |
| `gfm-agb train` | train set of the run's data volume, val and test sets, AnySat for the LP and MLP runs | `gfm-agb data fetch train-100 val test` (or `train-10`, `train-5`, `train-1`), `gfm-agb models fetch --run RUN_ID` for LP and MLP runs |

Each command checks its files before it starts. If data, checkpoints or predictions are missing,
it stops and names the command to run first.

The archives on Zenodo:

| Set | Tiles | Sentinel-1 archive | Label archive | Extracted (Sentinel-1 + labels) |
|---|---:|---|---|---|
| `train-100` | 6952 | `s1_train_100.tar.gz` (5.9 GB) | `labels_train_100.tar.gz` (454.9 MB) | 7.3 GB + 1.8 GB |
| `train-10` | 695 | `s1_train_10.tar.gz` (593.3 MB) | `labels_train_10.tar.gz` (45.6 MB) | 729.4 MB + 182.4 MB |
| `train-5` | 347 | `s1_train_5.tar.gz` (295.4 MB) | `labels_train_5.tar.gz` (22.6 MB) | 364.2 MB + 91.1 MB |
| `train-1` | 69 | `s1_train_1.tar.gz` (58.7 MB) | `labels_train_1.tar.gz` (4.6 MB) | 72.4 MB + 18.1 MB |
| `val` | 1737 | `s1_val.tar.gz` (1.5 GB) | `labels_val.tar.gz` (115.3 MB) | 1.8 GB + 455.9 MB |
| `test` | 2773 | `s1_test.tar.gz` (2.3 GB) | `labels_test.tar.gz` (180.0 MB) | 2.9 GB + 727.9 MB |

`gfm-agb data fetch` downloads the sets that you name, one or more of `train-100`, `train-10`,
`train-5`, `train-1`, `val` and `test`, for example `gfm-agb data fetch val test`. `--labels-only`
downloads only their label archives. The subsets `train-10`, `train-5` and `train-1` are part of
`train-100` but come as separate archives. `gfm-agb data fetch all` downloads all 12 archives
(11.5 GB, 16.5 GB extracted). The archives are checked (SHA-256), extracted to `data/biomassters/`
and then deleted. `--keep-archives` keeps them and `--source DIR` takes them from a local folder
instead of Zenodo, for example files downloaded one by one from the Zenodo page.
`gfm-agb data verify` compares the extracted tiles with the split lists in `data/splits/`.

`gfm-agb models fetch` downloads the checkpoints of the runs that you name, for example
`gfm-agb models fetch --run unet_100 lp_1`, or of all 18 runs with `--all`. The run IDs are listed
under [Runs](#runs) and by `gfm-agb runs list`. The checkpoints go to `data/checkpoints/` and are
checked (U-Net 124.2 MB, MLP 3.2 MB, LP 8.3 kB per run). For the LP and MLP runs, the command also
downloads AnySat to `data/anysat/` (code 2.6 MB, weights 503.8 MB), which `gfm-agb train` needs as
well. `--source DIR` takes the checkpoints from a local folder instead of Zenodo.

## Reproducing the results

| In the thesis | Command | Output |
|---|---|---|
| Tab. 4.3, 4.4, 4.7 to 4.12 | `gfm-agb tables` | `outputs/tables/` |
| Training curves | stored in [results/figures/training_curves/](results/figures/training_curves/), redrawn with `gfm-agb curves` | `outputs/figures/training_curves/` |
| Fig. 3.3 | `gfm-agb figure 3.3` | `outputs/figures/` |
| Test metrics of the 18 runs | `gfm-agb evaluate --all` | `outputs/runs/`, `outputs/comparison.csv` |
| Regression statistics of Sect. 4.4.1 | `gfm-agb evaluate` (12 runs of Fig. 4.4) | `outputs/regression_stats.csv` |
| Fig. 4.1, 4.2, 4.3 | `gfm-agb figure 4.1` (4.2, 4.3) | `outputs/figures/` |
| Fig. 4.4 | `gfm-agb figure 4.4`, after `evaluate` | `outputs/figures/` |
| Training of the 18 runs | `gfm-agb train --run RUN_ID ...` or `--all` | `outputs/training/` |

`gfm-agb --help` lists all commands, and every command explains its options with `--help`.

### Runs

The 18 runs and their names in the thesis (`gfm-agb runs list`, settings with
`gfm-agb runs show RUN_ID`):

```
run_id               configuration in the thesis                max. epochs patience
------------------------------------------------------------------------------------
unet_100             U-Net, Vanilla, 100%                               100       10
unet_100_mask400     U-Net, Masking AGB targets > 400, 100%             100       10
unet_100_wloss1p5    U-Net, Weighted Loss (Factor 1.5), 100%            100       10
unet_100_wloss5      U-Net, Weighted Loss (Factor 5.0), 100%            100       10
unet_100_wloss10     U-Net, Weighted Loss (Factor 10.0), 100%           100       10
unet_100_wloss100    U-Net, Weighted Loss (Factor 100.0), 100%          100       10
unet_100_wloss1000   U-Net, Weighted Loss (Factor 1000.0), 100%         100       10
unet_10              U-Net, 10%                                         200       20
unet_5               U-Net, 5%                                          400       40
unet_1               U-Net, 1%                                         2000      200
lp_100               LP, 100%                                           100       10
lp_10                LP, 10%                                            200       20
lp_5                 LP, 5%                                             400       40
lp_1                 LP, 1%                                            2000      200
mlp_100              MLP, 100%                                          100       10
mlp_10               MLP, 10%                                           200       20
mlp_5                MLP, 5%                                            400       40
mlp_1                MLP, 1%                                           2000      200
```

### Stored results

`results/` holds the results of the thesis: `runs/<run_id>/test_metrics.txt` and
`training_history.csv` of each run, `regression_stats.csv` and the training curves.
`gfm-agb tables` and `gfm-agb curves` read them by default. With `--results-dir outputs/training`,
or the folder given to `gfm-agb train --output-dir`, they use retrained runs instead.

### Evaluation

`gfm-agb evaluate` runs the published checkpoints on the test set as in the thesis (batch size 8,
fp16 autocast) and writes `test_metrics.txt` and `environment.txt` per run to `outputs/runs/`.
It then compares every value with the stored one and prints the difference (new minus stored),
also saved in `outputs/comparison.csv`. `--with-val` also recomputes the validation metrics at the
best epoch.

### Training

`gfm-agb train` trains runs with the settings in `configs/`, saves a checkpoint after every epoch
and continues an interrupted run with `--resume`, with the same order of the training data and
the same random state as an uninterrupted run. The order of the training data does not depend on
`--num-workers`. After
training, the run is tested with its best checkpoint and compared with the stored results,
including the relative difference of the test RMSE in percent (`outputs/training/comparison.csv`).

### More figures

- `gfm-agb agb-maps by-volume --model {unet,lp,mlp}`: one model over the training data volumes
  (with the default tiles: Fig. 4.1 to 4.3). Options: `--tiles`, `--order`, `--transpose`.
- `gfm-agb agb-maps by-model --volume {100,10,5,1}`: the three models at one data volume.
- `gfm-agb agb-maps by-tile --tile ID`: one tile, all data volumes, one color scale.
- `gfm-agb density --model ... --volume ...`: one panel of Fig. 4.4. Options: `--width MM`,
  `--scale {thesis,own}`.
- `gfm-agb tiles preview`: a random selection of test tiles to choose tiles for the maps.

## Notes on reproducibility

- Evaluating the published checkpoints reproduces the stored test metrics up to small
  floating-point differences. Retraining does not give bit-identical results: they depend on the
  GPU, on fp16 arithmetic and on FlashAttention. The validation MSE changes by a few percent from
  epoch to epoch, so the best epoch of a retrained run, and with it the test metrics, can differ
  from the stored ones.
- AnySat is used at commit `5f6f475` of github.com/gastruc/AnySat, with the weights
  `models/AnySat.pth` of huggingface.co/g-astruc/AnySat at revision `f56149c`.
  `gfm-agb models fetch` downloads both and checks their SHA-256.

## Configuration

`configs/defaults.yaml` holds the settings shared by all runs (Tab. 4.1), `configs/runs/` one file
per run with the maximum number of epochs and the patience (Tab. 4.2), and for six runs a loss
variant. AGB values are in t per 10 m x 10 m pixel. The `masked` variant excludes pixels with AGB
above `threshold` from the training loss. The `weighted` variant multiplies the loss of pixels
with AGB within `weight_range` (bounds included) by `factor`. Both act on the training loss only.
Validation and test use all pixels. `configs/data.yaml` and `configs/models.yaml` list the
Zenodo files and their SHA-256.

`data/splits/` holds the tile IDs of the training, validation and test sets and of the subsets,
`data/stats/` the standardization statistics of each training data volume.
[docs/split_creation.py](docs/split_creation.py) documents how the split lists were created.
Running it again does not necessarily give the same IDs, since it depends on the order of the
files.

## Repository layout

```
configs/        settings of the runs, Zenodo files
data/           split lists, statistics, comparison values (Tab. 4.12), downloads
docs/           creation of the split lists
environment/    pinned dependencies
notebooks/      notebook that runs all steps
results/        stored results of the thesis
src/gfm_agb/    package and command-line tool
tests/          tests (pytest)
outputs/        new results (not versioned)
```

## Citation

Please cite the thesis. [CITATION.cff](CITATION.cff) contains the details:

Felix Morgalla, "Leveraging Geospatial Foundation Models for Biomass Estimation from SAR Imagery",
Master's thesis, TU Berlin, 2026.

## Licenses

- Code: MIT, see [LICENSE](LICENSE).
- Data: CC BY 4.0. The archives contain unchanged files of BioMassters (CC BY 4.0).
- Checkpoints: CC BY 4.0.
- AnySat code (downloaded by `gfm-agb models fetch`): MIT.
- FlashAttention wheel: BSD 3-Clause (flash-attention and CUTLASS). The license texts are in the
  Zenodo record of the checkpoints.
