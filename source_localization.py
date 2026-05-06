"""dSPM source localization with parcel time-course extraction."""
from __future__ import annotations
import gc
from pathlib import Path
import mne
import numpy as np


def _process_subject(subject: str, fif_dir: Path, out_dir: Path,
                     fs_subjects_dir: Path, conditions, *,
                     src_spacing, add_dist, mindist, parc,
                     eog_chs, so_chs, emg_chs, n_jobs) -> None:
    bem_file = fs_subjects_dir / subject / "bem" / f"{subject}-bem-sol.fif"
    bem = mne.read_bem_solution(bem_file)

    src_file = fs_subjects_dir / subject / "bem" / f"{subject}-{src_spacing}-src.fif"
    if src_file.exists():
        src = mne.read_source_spaces(src_file)
    else:
        src = mne.setup_source_space(
            subject, spacing=src_spacing,
            subjects_dir=str(fs_subjects_dir), add_dist=add_dist,
        )
        mne.write_source_spaces(str(src_file), src)

    trans_file = fs_subjects_dir / subject / f"{subject}-trans.fif"
    trans = str(trans_file) if trans_file.exists() else None
    names_file = out_dir / "parcel_names.txt"

    for cond in conditions:
        cond_out = out_dir / cond
        cond_out.mkdir(parents=True, exist_ok=True)
        for f in sorted((fif_dir / cond).glob(f"{subject}*.*")):
            out_f = cond_out / f"{f.stem}_parcel_timecourses.npy"
            if out_f.exists():
                continue
            reader = mne.io.read_raw_eeglab if f.suffix.lower() == ".set" else mne.io.read_raw_fif
            raw = reader(str(f), preload=True)

            present_eog = [c for c in eog_chs if c in raw.ch_names]
            if present_eog:
                raw.set_channel_types({c: "eog" for c in present_eog})
            drop = (present_eog
                    + [c for c in so_chs  if c in raw.ch_names]
                    + [c for c in emg_chs if c in raw.ch_names])
            if drop:
                raw.drop_channels(drop)

            raw.set_eeg_reference("average", projection=True)
            raw.apply_proj()

            cov = mne.compute_raw_covariance(
                raw.copy().pick_types(eeg=True, eog=False), method="shrunk"
            )
            fwd = mne.make_forward_solution(
                raw.info, trans=trans, src=src, bem=bem,
                eeg=True, meg=False, mindist=mindist, n_jobs=n_jobs,
            )
            inv = mne.minimum_norm.make_inverse_operator(
                raw.info, fwd, cov, loose=0.2, depth=0.8
            )
            stc = mne.minimum_norm.apply_inverse_raw(
                raw, inv, lambda2=1.0 / 9.0, method="dSPM", pick_ori="normal"
            )
            labels = [l for l in mne.read_labels_from_annot(
                          subject, subjects_dir=str(fs_subjects_dir), parc=parc)
                      if "unknown" not in l.name.lower()]
            if not names_file.exists():
                names_file.write_text("\n".join(l.name for l in labels))
            tc = mne.extract_label_time_course(stc, labels, inv["src"], mode="mean_flip")
            np.save(out_f, tc)
            del raw, fwd, inv, stc, tc, labels
            gc.collect()


def localize_sources(fif_dir: Path, out_dir: Path, fs_subjects_dir: Path,
                     conditions, **kwargs) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for subj_dir in sorted(Path(fs_subjects_dir).iterdir()):
        if subj_dir.is_dir():
            _process_subject(
                subj_dir.name, fif_dir, out_dir, fs_subjects_dir,
                conditions, **kwargs,
            )