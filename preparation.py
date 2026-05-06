"""Apply per-condition channel montages to raw EEGLAB recordings."""
from __future__ import annotations
import re
from pathlib import Path
import mne

_FN = re.compile(r"x(?P<sub>\d+-\d{3})_rj_(?P<cond>eo|ec)\.set")


def apply_montages(set_dir: Path, fs_subjects_dir: Path,
                   montage_dir: Path, out_dir: Path) -> None:
    for set_path in sorted(set_dir.glob("x*_rj_*.set")):
        m = _FN.match(set_path.name)
        if not m:
            continue
        subj, cond = m["sub"], m["cond"]
        if not (fs_subjects_dir / subj).is_dir():
            continue
        chan_fif = montage_dir / cond / f"{subj}_r_{cond}.fif"
        if not chan_fif.exists():
            raise FileNotFoundError(chan_fif)
        raw = mne.io.read_raw_eeglab(str(set_path), preload=True)
        montage = mne.io.read_raw_fif(str(chan_fif), preload=False).get_montage()
        raw.set_montage(montage, match_case=False)
        cond_out = out_dir / cond
        cond_out.mkdir(parents=True, exist_ok=True)
        raw.save(str(cond_out / f"{subj}_rj_{cond}.fif"), overwrite=True)