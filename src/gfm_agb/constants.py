"""Fixed values that are the same for all runs (run settings are in ``configs/``)."""

# BioMassters month index: 00 = September ... 10 = July ... 11 = August.
MONTH = "july"
SAR_FILE_SUFFIX = "_S1_10.tif"
LABEL_FILE_SUFFIX = "_agbm.tif"

# VV, VH and VV - VH, all in dB.
IN_CHANNELS = 3
CHANNEL3_MODE = "difference"

TILE_SIZE_PX = 256
PIXEL_SIZE_M = 10
TILE_EXTENT_M = TILE_SIZE_PX * PIXEL_SIZE_M

# Day of year passed to AnySat's temporal encoding (mid-July).
DAY_OF_YEAR = 196
ANYSAT_MODALITY = "s1"
ANYSAT_OUTPUT_TYPE = "dense"
ANYSAT_EMBED_DIM = 768
# The dense output concatenates patch and sub-patch tokens.
ANYSAT_FEATURE_DIM = 2 * ANYSAT_EMBED_DIM

DEFAULT_NUM_WORKERS = 4
