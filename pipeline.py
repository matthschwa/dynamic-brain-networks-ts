"""Source-space EEG connectivity pipeline."""
from pathlib import Path

from preparation import apply_montages
from source_localization import localize_sources
from ciplv import compute_ciplv
from states import compute_states

# === Paths =============================================================
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DERIV = ROOT / "derivatives"

SET_DIR         = DATA  / "raw_set"
FS_SUBJECTS_DIR = DATA  / "freesurfer"
MONTAGE_DIR     = DATA  / "channel_locations"
FIF_DIR         = DERIV / "fif"
SRC_DIR         = DERIV / "source"
CIPLV_DIR       = DERIV / "ciplv"
STATES_DIR      = DERIV / "states"

# === Acquisition =======================================================
SFREQ      = 512.0
CONDITIONS = ("eo", "ec")

# === Source localization ===============================================
SRC_SPACING = "oct6"
ADD_DIST    = True
MINDIST     = 3.5
PARC        = "aparc.DKTatlas"
EOG_CHS     = ("HEOG2", "HEOG1", "IO1", "IO2")
SO_CHS      = ("SO1", "SO2")
EMG_CHS     = ("EMG_L_MAP", "EMG_R_MAP")
N_JOBS_FWD  = 1

# === ciPLV =============================================================
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta":  (13.0, 30.0),
    "gamma": (30.0, 99.9),
}
WIN_SEC    = 0.3
OVL_SEC    = 0.2
EPS        = 1e-10
N_JOBS_PLV = 4

# === Clustering ========================================================
N_CLUSTERS   = 4
THRESHOLD    = 0.10
RANDOM_STATE = 0


def main() -> None:
    apply_montages(SET_DIR, FS_SUBJECTS_DIR, MONTAGE_DIR, FIF_DIR)
    localize_sources(
        FIF_DIR, SRC_DIR, FS_SUBJECTS_DIR, CONDITIONS,
        src_spacing=SRC_SPACING, add_dist=ADD_DIST, mindist=MINDIST,
        parc=PARC, eog_chs=EOG_CHS, so_chs=SO_CHS, emg_chs=EMG_CHS,
        n_jobs=N_JOBS_FWD,
    )
    compute_ciplv(
        SRC_DIR, CIPLV_DIR, BANDS, CONDITIONS,
        sfreq=SFREQ, win_sec=WIN_SEC, ovl_sec=OVL_SEC,
        eps=EPS, n_jobs=N_JOBS_PLV,
    )
    compute_states(
        CIPLV_DIR, STATES_DIR, SRC_DIR, BANDS, CONDITIONS,
        n_clusters=N_CLUSTERS, threshold=THRESHOLD,
        win_sec=WIN_SEC, ovl_sec=OVL_SEC, random_state=RANDOM_STATE,
    )


if __name__ == "__main__":
    main()