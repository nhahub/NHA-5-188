"""Stage 3: causal pose features, auditable annotation corrections, stable CSVs.

No pose inference or network access is required to rebuild features from keypoints.
Ground duration is a horizontal-posture proxy, never a ground-truth fall label.
"""
import argparse
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
import platform
import numpy as np
import pandas as pd

KP = ['nose', 'l_eye', 'r_eye', 'l_ear', 'r_ear', 'l_shoulder', 'r_shoulder',
      'l_elbow', 'r_elbow', 'l_wrist', 'r_wrist', 'l_hip', 'r_hip',
      'l_knee', 'r_knee', 'l_ankle', 'r_ankle']
CORE = ['box_ratio', 'box_cy_n', 'torso_angle_deg', 'hip_y_n']
GROUP = ['sequence_id', 'camera_id', 'person_id']
KEY = GROUP + ['frame_id']
IDS = GROUP + ['window_id', 'start_frame', 'end_frame', 'window_frame_count', 'is_partial_window']
OVERRIDE_COLUMNS = GROUP + ['start_frame', 'end_frame', 'fall_event', 'reviewer', 'reason']
BASE = ['box_ratio', 'box_width_n', 'box_height_n', 'box_area_frac', 'box_cx_n', 'box_cy_n', 'torso_angle_deg', 'hip_y_n', 'head_y_n', 'kp_visible_frac']
RATES = ['box_cx_speed_w_s', 'box_cy_speed_h_s', 'box_height_speed_h_s', 'box_area_speed_s',
         'hip_y_speed_h_s', 'head_y_speed_h_s', 'angle_speed_deg_s', 'hip_y_accel_h_s2', 'joint_speed_h_s']


@dataclass(frozen=True)
class Config:
    window_frames: int = 30
    stride_frames: int = 15
    fps: float | None = 30.0
    legacy_frame_height: int = 480
    legacy_frame_width: int = 640
    min_fall_frames: int = 15
    keypoint_conf: float = .30
    max_gap_s: float = .20
    min_core_fraction: float = .50
    ground_angle_deg: float = 60.0
    ground_box_ratio: float = 1.0
    target_mode: str = 'event'
    policy_confirmed: bool = True  # user requested preserving the existing policy
    timing_verified: bool = False
    alignment_verified: bool = False

    def __post_init__(self):
        if self.window_frames < 3 or self.stride_frames < 1:
            raise ValueError('Window must be >=3 frames; stride must be positive.')
        if not 1 <= self.min_fall_frames <= self.window_frames:
            raise ValueError('min_fall_frames must be within the window.')
        if self.fps is not None and (not np.isfinite(self.fps) or self.fps <= 0):
            raise ValueError('fps must be positive, or None when timestamps are supplied.')
        if self.target_mode != 'event':
            raise ValueError('This version preserves the agreed event-only target.')
        if not 0 < self.min_core_fraction <= 1 or not 0 <= self.keypoint_conf <= 1:
            raise ValueError('Invalid confidence / usable fraction.')
        if (not np.isfinite(self.max_gap_s) or self.max_gap_s <= 0
                or self.legacy_frame_height <= 0 or self.legacy_frame_width <= 0):
            raise ValueError('Time gap and image dimensions must be positive.')
        if (not np.isfinite(self.ground_angle_deg) or not 0 <= self.ground_angle_deg <= 90
                or not np.isfinite(self.ground_box_ratio) or self.ground_box_ratio <= 0):
            raise ValueError('Ground angle must be finite in [0,90]; ratio must be positive.')


def feature_columns():
    return ([f'{c}_{s}' for c in BASE for s in ('mean', 'min', 'max', 'std', 'delta')]
            + [f'{c}_{s}' for c in RATES for s in ('mean', 'absmax', 'max')]
            + ['raw_missing_frac', 'ground_known_frac', 'ground_fraction_known',
               'ground_time_window_s', 'ground_run_end_s', 'ground_run_max_s'])


def _numeric(d, columns):
    for c in columns:
        d[c] = pd.to_numeric(d[c], errors='raise').replace([np.inf, -np.inf], np.nan)


def prepare_frames(raw, cfg=Config()):
    d = raw.copy()
    required = ['sequence_id', 'camera_id', 'frame_id', 'x1', 'y1', 'x2', 'y2']
    required += [f'{p}_{s}' for p in KP for s in ('x', 'y', 'conf')]
    absent = sorted(set(required) - set(d.columns))
    if absent:
        raise ValueError(f'Missing columns: {absent}. Use frame keypoints, not pose_windows.csv.')
    if d.empty:
        raise ValueError('No keypoint rows.')
    if 'person_id' not in d:
        d['person_id'] = 'single'
    if d[KEY].isna().any().any():
        raise ValueError('Missing sequence/camera/person/frame identifier.')
    for c in GROUP:
        d[c] = d[c].astype(str)
        if d[c].str.strip().eq('').any():
            raise ValueError(f'Blank {c}.')
    _numeric(d, ['frame_id'])
    if d.frame_id.isna().any() or d.frame_id.mod(1).ne(0).any():
        raise ValueError('Frame IDs must be finite integers.')
    d['frame_id'] = d.frame_id.astype('int64')
    if d.duplicated(KEY).any():
        raise ValueError('Duplicate frame IDs within sequence/camera/person.')
    d = d.sort_values(KEY).reset_index(drop=True)
    for c, default in [('frame_height', cfg.legacy_frame_height), ('frame_width', cfg.legacy_frame_width)]:
        if c not in d:
            d[c] = default
            d[c + '_source'] = 'legacy_assumption'
        _numeric(d, [c])
        if d[c].isna().any() or d[c].le(0).any():
            raise ValueError(f'{c} must be positive and known.')
    if 'timestamp_s' not in d:
        if cfg.fps is None:
            raise ValueError('Provide timestamp_s or an explicit nominal fps.')
        d['timestamp_s'] = (d.frame_id - d.groupby(GROUP).frame_id.transform('min')) / cfg.fps
        d['timing_source'] = 'nominal_fps_assumption'
    else:
        _numeric(d, ['timestamp_s'])
        if 'timing_source' not in d:
            d['timing_source'] = 'supplied_timestamps'
    if d.timestamp_s.isna().any():
        raise ValueError('Missing timestamps: supply actual times or explicitly regenerate nominal times.')
    for _, g in d.groupby(GROUP, sort=False):
        if g.timestamp_s.diff().iloc[1:].le(0).any():
            raise ValueError('Timestamps must strictly increase within each person sequence.')
    _numeric(d, ['x1', 'y1', 'x2', 'y2'] + [f'{p}_{s}' for p in KP for s in ('x', 'y', 'conf')])
    for p in KP:
        c = d[f'{p}_conf']
        if c.dropna().lt(0).any() or c.dropna().gt(1).any():
            raise ValueError(f'Confidence outside [0,1]: {p}')
    if 'label' not in d:
        d['label'] = np.nan
    _numeric(d, ['label'])
    if not d.label.dropna().isin([-1, 0, 1]).all():
        raise ValueError('Original posture labels must be -1,0,1 or missing.')
    if 'activity' not in d:
        d['activity'] = pd.NA
    if not d.activity.dropna().isin(['Fall', 'ADL']).all():
        raise ValueError('Activity metadata must be Fall or ADL or missing.')
    # Resolve sequence metadata from all available annotations, not the first row.
    # Do not infer metadata from a filename or from pose features.
    d['sequence_activity'] = pd.NA
    for _, g in d.groupby(GROUP, sort=False):
        acts = g.activity.dropna().unique()
        if len(acts) > 1:
            raise ValueError('Conflicting sequence activity metadata.')
        if len(acts):
            d.loc[g.index, 'sequence_activity'] = acts[0]
    # All ADL sequences are negative even when a posture annotation is missing.
    # In Fall sequences, only source posture label 0 seeds a FALLING event frame.
    # Source label 1 (lying/fallen) is never counted toward the event threshold.
    d['target_frame'] = pd.Series(pd.NA, index=d.index, dtype='Int64')
    adl = d.sequence_activity.eq('ADL')
    d.loc[adl, 'target_frame'] = 0
    fall_known = d.sequence_activity.eq('Fall') & d.label.notna()
    d.loc[fall_known, 'target_frame'] = d.loc[fall_known, 'label'].eq(0).astype(int)
    d['target_source'] = np.where(adl | fall_known, 'sequence_policy_plus_posture_annotation', 'unknown')
    return d


def apply_overrides(frames, overrides):
    """Apply reviewed frame intervals to target_frame; never change source label/activity."""
    d = frames.copy()
    audit = []
    if overrides is None or overrides.empty:
        return d, pd.DataFrame(columns=OVERRIDE_COLUMNS + ['affected_frames', 'changed_frames'])
    absent = sorted(set(OVERRIDE_COLUMNS) - set(overrides.columns))
    if absent:
        raise ValueError(f'Missing override columns: {absent}')
    used = np.zeros(len(d), dtype=bool)
    for row in overrides.to_dict('records'):
        for c in GROUP + ['reviewer', 'reason']:
            if pd.isna(row[c]) or not str(row[c]).strip():
                raise ValueError(f'Override needs {c}.')
        for c in ['start_frame', 'end_frame']:
            v = float(row[c])
            if not np.isfinite(v) or v != int(v):
                raise ValueError('Override interval bounds must be integers.')
            row[c] = int(v)
        if row['start_frame'] > row['end_frame']:
            raise ValueError('Override interval is reversed.')
        value = str(row['fall_event']).strip().lower()
        if value in ('0', '0.0', '1', '1.0'):
            target = int(float(value))
        elif value == 'unknown':
            target = pd.NA
        else:
            raise ValueError('fall_event must be 0, 1 or unknown; blanks are not corrections.')
        mask = d.frame_id.between(row['start_frame'], row['end_frame'])
        for c in GROUP:
            mask &= d[c].eq(str(row[c]))
        n = int(mask.sum())
        if not n:
            raise ValueError(f'Override matches no frames: {row}')
        selected = d.loc[mask, 'frame_id']
        if selected.min() != row['start_frame'] or selected.max() != row['end_frame']:
            raise ValueError('Override boundaries must identify existing frames.')
        if used[mask.to_numpy()].any():
            raise ValueError('Overlapping overrides: resolve them explicitly.')
        used |= mask.to_numpy()
        before = d.loc[mask, 'target_frame']
        changed = int(before.notna().sum()) if pd.isna(target) else int((before.isna() | before.ne(target)).sum())
        d.loc[mask, 'target_frame'] = target
        d.loc[mask, 'target_source'] = 'manual_review'
        audit.append(dict(**row, affected_frames=n, changed_frames=changed))
    return d, pd.DataFrame(audit)


def frame_features(d, cfg=Config()):
    """One person/sequence, causal. No interpolation or future-baseline normalization."""
    if d[GROUP].drop_duplicates().shape[0] != 1:
        raise ValueError('frame_features expects exactly one person sequence.')
    d = d.sort_values('frame_id').reset_index(drop=True).copy()
    f = d.copy()
    h = d.frame_height
    dt = d.timestamp_s.diff()
    contiguous = d.frame_id.diff().eq(1) & dt.gt(0) & dt.le(cfg.max_gap_s)
    contiguous &= d.frame_height.eq(d.frame_height.shift()) & d.frame_width.eq(d.frame_width.shift())
    f['continuous_from_previous'] = contiguous
    valid = {}
    points = {}
    for p in KP:
        ok = d[f'{p}_conf'].ge(cfg.keypoint_conf) & d[f'{p}_conf'].gt(0) & d[[f'{p}_x', f'{p}_y']].notna().all(axis=1)
        ok &= d[f'{p}_x'].between(0, d.frame_width) & d[f'{p}_y'].between(0, h)
        valid[p] = ok
        points[p] = (d[f'{p}_x'].where(ok), d[f'{p}_y'].where(ok))
    f['kp_visible_frac'] = pd.DataFrame(valid).mean(axis=1)
    bw, bh = d.x2 - d.x1, d.y2 - d.y1
    good_box = bw.gt(0) & bh.gt(0) & d[['x1','y1','x2','y2']].notna().all(axis=1)
    good_box &= d.x1.ge(0) & d.y1.ge(0) & d.x2.le(d.frame_width) & d.y2.le(h)
    f['box_ratio'] = (bw / bh).where(good_box)
    f['box_width_n'] = (bw / d.frame_width).where(good_box)
    f['box_height_n'] = (bh / h).where(good_box)
    f['box_area_frac'] = ((bw * bh) / (d.frame_width * h)).where(good_box)
    f['box_cx_n'] = ((d.x1 + d.x2) / (2 * d.frame_width)).where(good_box)
    f['box_cy_n'] = ((d.y1 + d.y2) / (2 * h)).where(good_box)
    shx = (points['l_shoulder'][0] + points['r_shoulder'][0]) / 2
    shy = (points['l_shoulder'][1] + points['r_shoulder'][1]) / 2
    hpx = (points['l_hip'][0] + points['r_hip'][0]) / 2
    hpy = (points['l_hip'][1] + points['r_hip'][1]) / 2
    dx, dy = shx - hpx, shy - hpy
    f['torso_angle_deg'] = np.degrees(np.arctan2(dx.abs(), dy.abs())).where(dx.pow(2).add(dy.pow(2)).gt(1e-8))
    f['hip_y_n'] = hpy / h
    f['head_y_n'] = points['nose'][1] / h
    for source, dest in [('box_cx_n','box_cx_speed_w_s'), ('box_cy_n','box_cy_speed_h_s'),
                         ('box_height_n','box_height_speed_h_s'), ('box_area_frac','box_area_speed_s'),
                         ('hip_y_n','hip_y_speed_h_s'), ('head_y_n','head_y_speed_h_s'),
                         ('torso_angle_deg','angle_speed_deg_s')]:
        f[dest] = (f[source].diff() / dt).where(contiguous)
    f['hip_y_accel_h_s2'] = (f.hip_y_speed_h_s.diff() / ((dt + dt.shift()) / 2)).where(contiguous & contiguous.shift(fill_value=False))
    speeds = []
    for x, y in points.values():
        speeds.append((np.hypot((x / h).diff(), (y / h).diff()) / dt).where(contiguous))
    f['joint_speed_h_s'] = pd.concat(speeds, axis=1).mean(axis=1)
    known = f[['torso_angle_deg', 'box_ratio']].notna().all(axis=1)
    f['ground_candidate'] = pd.Series(np.nan, index=f.index)
    f.loc[known, 'ground_candidate'] = (f.loc[known, 'torso_angle_deg'].ge(cfg.ground_angle_deg)
                                       & f.loc[known, 'box_ratio'].ge(cfg.ground_box_ratio)).astype(float)
    # A run starts at the timestamp of its first observed positive. Missing data
    # ends a run, never freezes it. Frame/timestamp gaps and identity changes reset it.
    run, start = [], None
    for i, value in enumerate(f.ground_candidate):
        if pd.isna(value):
            start = None
            run.append(np.nan)
        elif value == 0:
            start = None
            run.append(0.)
        else:
            if start is None or not contiguous.iloc[i]:
                start = float(d.timestamp_s.iloc[i])
            run.append(float(d.timestamp_s.iloc[i]) - start)
    f['ground_run_s'] = run
    return f.replace([np.inf, -np.inf], np.nan)



def add_fall_state_labels(prepared):
    """Add annotation-derived state/timer metadata; these columns are NOT model predictors.

    URFD posture labels: -1 = not lying, 0 = temporary transition while falling,
    1 = lying on the ground. A label 1 becomes FALLEN only after a fall event
    has already been observed in a sequence marked Fall. ADL sequences are always
    NORMAL and can never enter FALLING/FALLEN/RECOVERED.
    """
    d = prepared.copy()
    event_seed = d['target_frame'].copy()  # preserve event onset while state labels are built
    d['state_target'] = 'UNKNOWN'
    d['fall_event_id'] = pd.NA
    d['fall_event_time_s'] = np.nan
    d['fallen_start_time_s'] = np.nan
    d['time_in_fallen_state_s'] = np.nan
    d['fallen_duration_s'] = np.nan
    d['recovered_after_fall'] = pd.Series(pd.NA, index=d.index, dtype='boolean')
    episode_rows = []

    for group_key, g0 in d.groupby(GROUP, sort=False):
        g = g0.sort_values(['timestamp_s', 'frame_id'])
        activity_values = g.sequence_activity.dropna().unique()
        activity = activity_values[0] if len(activity_values) else None
        seq, camera, person = group_key
        event_id = f'{seq}|{camera}|{person}|fall-1'

        # ADL has no fall event by dataset definition, regardless of lying posture.
        if activity == 'ADL':
            d.loc[g.index, 'state_target'] = 'NORMAL'
            d.loc[g.index, 'recovered_after_fall'] = False
            continue
        if activity != 'Fall':
            continue

        event_seen = False
        fallen_start = None
        event_time = None
        recovered = False
        recovery_time = None
        first_fallen_frame = None
        last_fallen_observed_t = None
        last_t = float(g.timestamp_s.iloc[-1])

        for idx, row in g.iterrows():
            t = float(row.timestamp_s)
            label = row.label
            seed_value = event_seed.loc[idx]
            is_event = pd.notna(seed_value) and int(seed_value) == 1

            if is_event and not event_seen:
                event_seen = True
                event_time = t
            if event_seen:
                d.at[idx, 'fall_event_id'] = event_id
                d.at[idx, 'fall_event_time_s'] = event_time

            if not event_seen:
                # Before the annotated transition, lying alone must not mean FALLEN.
                state = 'NORMAL' if pd.notna(label) else 'UNKNOWN'
            elif recovered:
                state = 'RECOVERED' if pd.notna(label) else 'UNKNOWN'
            elif not recovered and fallen_start is None:
                if pd.notna(label) and float(label) == 1:
                    fallen_start = t
                    last_fallen_observed_t = t
                    first_fallen_frame = int(row.frame_id)
                    state = 'FALLEN'
                elif is_event:
                    state = 'FALLING'
                elif pd.notna(label) and float(label) == -1:
                    # A transition was annotated, but no lying phase was observed.
                    state = 'RECOVERED'
                    recovered = True
                    recovery_time = t
                else:
                    state = 'UNKNOWN'
            else:
                if pd.notna(label) and float(label) == -1:
                    state = 'RECOVERED'
                    recovered = True
                    recovery_time = t
                elif pd.notna(label) and float(label) == 1:
                    last_fallen_observed_t = t
                    state = 'FALLEN'
                else:
                    state = 'UNKNOWN'

            d.at[idx, 'state_target'] = state
            if fallen_start is not None:
                d.at[idx, 'fallen_start_time_s'] = fallen_start
                # Elapsed time since first annotated post-fall lying frame. Keep it
                # running across annotation gaps; state_target still remains UNKNOWN
                # for those frames, so elapsed time is not misrepresented as a state.
                if not recovered:
                    d.at[idx, 'time_in_fallen_state_s'] = max(0.0, t - fallen_start)
                if recovered and recovery_time is not None:
                    # This is a completed duration only when recovery was observed.
                    d.at[idx, 'fallen_duration_s'] = max(0.0, recovery_time - fallen_start)
                    d.at[idx, 'recovered_after_fall'] = True
                else:
                    d.at[idx, 'recovered_after_fall'] = False
            elif recovered:
                d.at[idx, 'recovered_after_fall'] = True

        if event_seen:
            if fallen_start is not None:
                end_for_duration = recovery_time if recovery_time is not None else last_fallen_observed_t
                duration = max(0.0, end_for_duration - fallen_start) if end_for_duration is not None else np.nan
                duration_status = 'observed_until_recovery' if recovered else 'lower_bound_through_last_fallen_annotation'
            else:
                duration = np.nan
                duration_status = 'no_annotated_fallen_phase'
            episode_rows.append({
                'sequence_id': seq, 'camera_id': camera, 'person_id': person,
                'fall_event_id': event_id, 'fall_event_time_s': event_time,
                'fallen_start_time_s': fallen_start, 'recovery_time_s': recovery_time,
                'fallen_duration_s': duration if recovered else (duration if fallen_start is not None else np.nan),
                'recovered_after_fall': bool(recovered),
                'duration_status': duration_status,
                'first_fallen_frame': first_fallen_frame,
                'last_frame': int(g.frame_id.iloc[-1]),
                'sequence_end_time_s': last_t,
            })

    # The binary event target is 1 ONLY on frames whose annotation-derived state is FALLING.
    # FALLEN, NORMAL and RECOVERED frames are 0; unknown state remains unknown.
    binary_map = {'NORMAL': 0, 'FALLING': 1, 'FALLEN': 0, 'RECOVERED': 0}
    d['target_frame'] = d['state_target'].map(binary_map).astype('Int64')
    d['target_source'] = np.where(d.target_frame.notna(), d.target_source, 'unknown')
    # State/time labels are annotation metadata, never predictor features.
    d['recovered_after_fall'] = d['recovered_after_fall'].astype('boolean')
    return d, pd.DataFrame(episode_rows)


def summarize_window(w):
    row = {}
    core = CORE
    for c in BASE:
        v = w[c]
        row.update({f'{c}_mean': v.mean(), f'{c}_min': v.min(), f'{c}_max': v.max(),
                    f'{c}_std': v.std(ddof=0), f'{c}_delta': v.iloc[-1]-v.iloc[0]})
    for c in RATES:
        v = w[c].copy()
        # Rates summarized in this window use only intervals inside it.
        v.iloc[:2 if c == 'hip_y_accel_h_s2' else 1] = np.nan
        row.update({f'{c}_mean': v.mean(), f'{c}_absmax': v.abs().max(), f'{c}_max': v.max()})
    g = w.ground_candidate
    ground_dt = w.timestamp_s.diff().where(g.eq(1) & g.shift().eq(1) & w.continuous_from_previous)
    row.update(raw_missing_frac=float(w[core].isna().to_numpy().mean()),
               ground_known_frac=float(g.notna().mean()), ground_fraction_known=g.mean(),
               ground_time_window_s=float(ground_dt.sum()) if g.notna().any() else np.nan,
               ground_run_end_s=w.ground_run_s.iloc[-1], ground_run_max_s=w.ground_run_s.max())
    return row


def make_dataset(raw, cfg=Config(), overrides=None):
    prepared = prepare_frames(raw, cfg)
    prepared, correction_audit = apply_overrides(prepared, overrides)
    prepared, fall_episodes = add_fall_state_labels(prepared)
    frames, rows, audit = [], [], []
    features = feature_columns()
    core = CORE
    for _, d in prepared.groupby(GROUP, sort=True):
        f = frame_features(d, cfg)
        frames.append(f)

        # Full sliding windows, then one non-overlapping tail window if frames remain.
        starts = list(range(0, len(f) - cfg.window_frames + 1, cfg.stride_frames))
        specs = [(start, min(start + cfg.window_frames, len(f))) for start in starts]
        covered_until = specs[-1][1] if specs else 0
        if covered_until < len(f):
            specs.append((covered_until, len(f)))

        for start, stop in specs:
            w = f.iloc[start:stop]
            window_len = len(w)
            is_partial = window_len < cfg.window_frames
            ids = {c: str(w[c].iloc[0]) for c in GROUP}
            ids.update(window_id=f'{int(w.frame_id.iloc[0])}-{int(w.frame_id.iloc[-1])}',
                       start_frame=int(w.frame_id.iloc[0]), end_frame=int(w.frame_id.iloc[-1]),
                       window_frame_count=window_len, is_partial_window=is_partial)
            contiguous = bool(w.continuous_from_previous.iloc[1:].all())
            sufficient = bool(w[core].notna().mean().ge(cfg.min_core_fraction).all())
            known = w.target_frame.notna().all()
            target = int(w.target_frame.eq(1).sum() >= cfg.min_fall_frames) if known else pd.NA
            # Strict majority over the actual window length; RECOVERED votes as NORMAL.
            # A tie or lack of a strict majority remains UNKNOWN instead of guessing.
            state_votes = w.state_target.replace({'RECOVERED': 'NORMAL'})
            state_counts = {state: int(state_votes.eq(state).sum()) for state in ['NORMAL', 'FALLING', 'FALLEN']}
            top_state = max(state_counts, key=state_counts.get)
            state_majority = top_state if state_counts[top_state] > window_len / 2 else 'UNKNOWN'
            state_known_frames = int(state_votes.isin(['NORMAL', 'FALLING', 'FALLEN']).sum())
            target_state_consistent = pd.NA if state_majority == 'UNKNOWN' or pd.isna(target) else bool((int(target) == 1) == (state_majority == 'FALLING'))
            dominant_state_target = state_majority
            state_at_end = str(w.state_target.iloc[-1]) if pd.notna(w.state_target.iloc[-1]) else 'UNKNOWN'
            contains_fallen = bool(w.state_target.eq('FALLEN').any())
            fallen_time_at_end = w.time_in_fallen_state_s.iloc[-1]
            time_on_ground_at_end = fallen_time_at_end  # annotation-derived elapsed timer, metadata only
            event_id_at_end = w.fall_event_id.iloc[-1]
            fallen_duration_at_end = w.fallen_duration_s.iloc[-1]
            recovered_at_end = w.recovered_after_fall.iloc[-1]
            reason = 'noncontiguous_frames_or_time' if not contiguous else ('' if sufficient else 'insufficient_feature_data')
            audit.append(dict(**ids, start_time_s=w.timestamp_s.iloc[0], end_time_s=w.timestamp_s.iloc[-1],
                              elapsed_s=w.timestamp_s.iloc[-1]-w.timestamp_s.iloc[0],
                              sequence_activity=w.sequence_activity.iloc[0], source_labeled_frames=int(w.label.notna().sum()),
                              target_known_frames=int(w.target_frame.notna().sum()),
                              event_frames=int(w.target_frame.eq(1).sum()), lying_annotation_frames=int(w.label.eq(1).sum()),
                              manual_frames=int(w.target_source.eq('manual_review').sum()),
                              timing_source=w.timing_source.iloc[0], fall_target=target,
                              state_target=state_majority, dominant_state_target=dominant_state_target,
                              state_at_end=state_at_end, contains_fallen=contains_fallen,
                              state_normal_frames=state_counts['NORMAL'],
                              state_falling_frames=state_counts['FALLING'], state_fallen_frames=state_counts['FALLEN'],
                              state_known_frames=state_known_frames, target_state_consistent=target_state_consistent,
                              fall_event_id=event_id_at_end,
                              time_in_fallen_state_s=fallen_time_at_end,
                              time_on_ground_s=time_on_ground_at_end,
                              fallen_duration_s=fallen_duration_at_end,
                              recovered_after_fall=recovered_at_end,
                              exclusion_reason=reason))
            if reason:
                continue
            row = {**ids, **summarize_window(w)}
            row.update(fall_target=target, state_target=state_majority,
                       dominant_state_target=dominant_state_target, state_at_end=state_at_end,
                       contains_fallen=contains_fallen,
                       state_normal_frames=state_counts['NORMAL'], state_falling_frames=state_counts['FALLING'],
                       state_fallen_frames=state_counts['FALLEN'], state_known_frames=state_known_frames,
                       target_state_consistent=target_state_consistent, fall_event_id=event_id_at_end,
                       time_in_fallen_state_s=fallen_time_at_end, time_on_ground_s=time_on_ground_at_end,
                       fallen_duration_s=fallen_duration_at_end,
                       recovered_after_fall=recovered_at_end)
            rows.append(row)
    state_cols = ['state_target', 'dominant_state_target', 'state_at_end', 'contains_fallen', 'state_normal_frames', 'state_falling_frames', 'state_fallen_frames',
                  'state_known_frames', 'target_state_consistent', 'fall_event_id', 'time_in_fallen_state_s',
                  'time_on_ground_s', 'fallen_duration_s', 'recovered_after_fall']
    windows = pd.DataFrame(rows, columns=IDS + features + ['fall_target'] + state_cols)
    windows[features] = windows[features].astype('float64')
    windows['fall_target'] = windows.fall_target.astype('Int64')
    windows['contains_fallen'] = windows.contains_fallen.astype('boolean')
    windows['time_in_fallen_state_s'] = pd.to_numeric(windows.time_in_fallen_state_s, errors='coerce')
    windows['time_on_ground_s'] = pd.to_numeric(windows.time_on_ground_s, errors='coerce')
    windows['fallen_duration_s'] = pd.to_numeric(windows.fallen_duration_s, errors='coerce')
    windows['recovered_after_fall'] = windows.recovered_after_fall.astype('boolean')
    for c in ['start_frame', 'end_frame', 'window_frame_count']:
        windows[c] = windows[c].astype('int64')
    windows['is_partial_window'] = windows['is_partial_window'].astype('bool')
    metadata = pd.DataFrame(audit, columns=IDS + ['start_time_s', 'end_time_s', 'elapsed_s',
        'sequence_activity', 'source_labeled_frames', 'target_known_frames', 'event_frames',
        'lying_annotation_frames', 'manual_frames', 'timing_source', 'fall_target',
        'state_target', 'dominant_state_target', 'state_at_end', 'contains_fallen', 'fall_event_id', 'time_in_fallen_state_s', 'fallen_duration_s',
        'recovered_after_fall', 'exclusion_reason'])
    if not metadata.empty:
        metadata['fall_target'] = metadata.fall_target.astype('Int64')
        metadata['contains_fallen'] = metadata.contains_fallen.astype('boolean')
        metadata['time_in_fallen_state_s'] = pd.to_numeric(metadata.time_in_fallen_state_s, errors='coerce')
        metadata['fallen_duration_s'] = pd.to_numeric(metadata.fallen_duration_s, errors='coerce')
        metadata['recovered_after_fall'] = metadata.recovered_after_fall.astype('boolean')
    assert not np.isinf(windows[features].to_numpy()).any()
    return dict(windows=windows, metadata=metadata, frames=pd.concat(frames, ignore_index=True),
                fall_episodes=fall_episodes, corrections_audit=correction_audit)


def feature_dictionary():
    units = {'box_ratio':'ratio (>0)', 'box_width_n':'image-width fraction [0,1]',
             'box_height_n':'image-height fraction [0,1]', 'box_area_frac':'image-area fraction [0,1]',
             'box_cx_n':'image-width fraction [0,1]', 'box_cy_n':'image-height fraction [0,1]',
             'torso_angle_deg':'degrees [0,90]', 'hip_y_n':'image-height fraction [0,1]',
             'head_y_n':'image-height fraction [0,1]', 'kp_visible_frac':'fraction [0,1]'}
    definitions = {'box_ratio':'box width / height', 'box_width_n':'box width / image width',
                   'box_height_n':'box height / image height', 'box_area_frac':'box area / image area',
                   'box_cx_n':'box horizontal centre / image width', 'box_cy_n':'box vertical centre / image height',
                   'torso_angle_deg':'unsigned shoulder-midpoint to hip-midpoint angle from vertical',
                   'hip_y_n':'mean of both hip y coordinates / image height',
                   'head_y_n':'nose y / image height', 'kp_visible_frac':'valid confidence-qualified joints / 17'}
    rows = []
    for c in BASE:
        for s in ['mean','min','max','std','delta']:
            rows.append(dict(feature=f'{c}_{s}', definition=f'{s}: {definitions[c]}',
                             units=units[c] + ('; delta is last minus first, signed' if s=='delta' else ''),
                             missing='Unavailable if no valid observations; delta needs exact endpoints. std uses ddof=0.'))
    for c in RATES:
        if c == 'angle_speed_deg_s': u = 'degrees/s'
        elif 'accel' in c: u = 'image heights/s^2'
        elif c == 'box_cx_speed_w_s': u = 'image widths/s'
        elif c == 'box_area_speed_s': u = 'image-area fraction/s'
        else: u = 'image heights/s'
        for s in ['mean','absmax','max']:
            rows.append(dict(feature=f'{c}_{s}', definition=f'{s} of {c}; positive vertical velocity points down', units=u,
                             missing='Needs consecutive valid observations and timestamps; no derivative across gaps.'))
    special = {
        'raw_missing_frac':('fraction of unavailable samples across box ratio/centre, torso angle and hip y','fraction [0,1]'),
        'ground_known_frac':('frames where raw torso angle and box ratio are both known / window frames','fraction [0,1]'),
        'ground_fraction_known':('horizontal-posture candidates / known ground-state frames','fraction [0,1]'),
        'ground_time_window_s':('sum of intervals INSIDE window with candidate true at both endpoints; observed lower bound','seconds [0, window elapsed]'),
        'ground_run_end_s':('current continuous observed candidate run at window end; carries past-only state from earlier frames','seconds >=0; can exceed window'),
        'ground_run_max_s':('largest continuous observed candidate run value in window; carries past-only state','seconds >=0; can exceed window')}
    for c,(definition,units_) in special.items():
        rows.append(dict(feature=c,definition=definition,units=units_,missing='Unknown remains blank; an unknown ground state resets the continuous run.'))
    return pd.DataFrame(rows)


def export_dataset(result, out_dir, cfg=Config(), source_path=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    w, m, f = result['windows'], result['metadata'], result['frames']
    w.to_csv(out/'pose_windows_all.csv', index=False)
    w.dropna(subset=['fall_target']).to_csv(out/'pose_windows_labeled_REVIEW_REQUIRED.csv', index=False)
    m.to_csv(out/'window_metadata_DO_NOT_TRAIN.csv', index=False)
    m.loc[m.exclusion_reason.ne('') & m.fall_target.eq(1)].to_csv(out/'positive_windows_needing_pose_review.csv', index=False)
    f.to_csv(out/'frame_features_audit_DO_NOT_TRAIN.csv', index=False)
    # Annotation-derived state/timer outputs are metadata for evaluation and later runtime design.
    # Do not include them in the predictor allow-list.
    f[KEY + ['timestamp_s', 'activity', 'label', 'target_frame', 'state_target',
             'fall_event_id', 'fall_event_time_s', 'fallen_start_time_s',
             'time_in_fallen_state_s', 'fallen_duration_s', 'recovered_after_fall',
             'target_source']].to_csv(out/'frame_fall_state_timeline_DO_NOT_TRAIN.csv', index=False)
    result['fall_episodes'].to_csv(out/'fallen_episode_summary_DO_NOT_TRAIN.csv', index=False)
    result['corrections_audit'].to_csv(out/'applied_corrections.csv', index=False)
    f.loc[f.target_frame.isna(), KEY+['label','activity','target_source']].to_csv(out/'unknown_targets.csv', index=False)
    feature_dictionary().to_csv(out/'feature_definitions.csv', index=False)
    (out/'feature_columns.json').write_text(json.dumps(feature_columns(), indent=2), encoding='utf-8')
    schema = {c: 'string' for c in GROUP + ['window_id']}
    schema.update({c:'int64' for c in ['start_frame','end_frame','window_frame_count']})
    schema['is_partial_window'] = 'boolean: True when this row contains fewer than WINDOW_FRAMES'
    schema.update({c:'float64 (blank means missing)' for c in feature_columns()})
    schema['fall_target'] = 'nullable integer: 0, 1, or blank (unknown)'
    schema.update({
        'state_target': 'strict majority state over the actual window frames: NORMAL, FALLING, FALLEN; UNKNOWN if no state has > half the window. RECOVERED votes as NORMAL.',
        'state_normal_frames': 'number of frames voting NORMAL (includes RECOVERED)',
        'state_falling_frames': 'number of frames voting FALLING',
        'state_fallen_frames': 'number of frames voting FALLEN',
        'state_known_frames': 'number of frame slots with a known 3-state vote',
        'target_state_consistent': 'nullable audit flag comparing fall_target with majority state; not a predictor',
        'fall_event_id': 'metadata identifier; blank before a fall event and for ADL sequences',
        'time_in_fallen_state_s': 'annotation-derived elapsed seconds since first post-fall lying annotation; blank before lying onset',
        'time_on_ground_s': 'alias for time_in_fallen_state_s at window end; annotation metadata only, never a predictor',
        'fallen_duration_s': 'annotation-derived duration available after recovery; metadata only',
        'recovered_after_fall': 'nullable boolean metadata; never a predictor'
    })
    (out/'schema.json').write_text(json.dumps(schema, indent=2), encoding='utf-8')
    template = out/'label_overrides.csv'
    if not template.exists():  # Never overwrite the human's corrections.
        pd.DataFrame(columns=OVERRIDE_COLUMNS).to_csv(template, index=False)
    sequence_audit = f.groupby(GROUP).agg(frames=('frame_id','size'), first_frame=('frame_id','min'),
        last_frame=('frame_id','max'), source_labels=('label','count'), target_known=('target_frame','count'),
        mean_visible_frac=('kp_visible_frac','mean'))
    sequence_audit.to_csv(out/'sequence_audit.csv')
    summary = dict(sequences=int(f.sequence_id.nunique()), input_frames=len(f), candidate_windows=len(m),
                   usable_windows=len(w), excluded_windows=len(m)-len(w),
                   known_target_windows=int(w.fall_target.notna().sum()), unknown_target_windows=int(w.fall_target.isna().sum()),
                   positive_windows=int(w.fall_target.eq(1).sum()), negative_windows=int(w.fall_target.eq(0).sum()),
                   fall_episodes=int(len(result['fall_episodes'])),
                   recovered_episodes=int(result['fall_episodes'].recovered_after_fall.sum()) if not result['fall_episodes'].empty else 0,
                   source_unannotated_frames=int(f.label.isna().sum()), feature_count=len(feature_columns()))
    manifest = dict(config=asdict(cfg), summary=summary, python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
        target_policy=f'All window frame targets must be known; fall_target=1 when at least {cfg.min_fall_frames} frame targets are FALLING. For URFD, only transition/posture label 0 in a Fall sequence can seed FALLING; label 1 is FALLEN after the event and never counts toward the threshold. All ADL frames/windows are fall_target=0.',
        state_policy='Frame state is annotation-derived: ADL always NORMAL; Fall sequence is NORMAL before event, FALLING on transition frames, FALLEN only when posture label 1 follows a fall event, and RECOVERED on first later label -1. Window state is strict majority over all window frames; RECOVERED votes NORMAL; no strict majority => UNKNOWN. State/timer columns are metadata, not predictors.',
        time='Timestamps preferred. Legacy nominal FPS is an explicit assumption. 30 frames at 30fps span 29/30 seconds between first and last observations; actual elapsed time is stored per window.',
        ground_proxy='Raw confident torso angle >= threshold AND box width/height >= threshold. No labels, no floor-contact inference, no future frames. Unknown resets run.',
        coordinates='Original image pixel x right / y down. Heights and Euclidean motion normalized by image height, not physical height. Not invariant to camera viewpoint/distance.',
        cleaning='No interpolation, smoothing or zero-fill. Confidence-masked joints and invalid geometry are missing. Model imputation fits on training data only.',
        status='REVIEW_REQUIRED: verify RGB/depth alignment, timestamps, overlays and difficult ADLs before training release.')
    if source_path is not None:
        manifest['source_file'] = Path(source_path).name
        manifest['source_sha256'] = hashlib.sha256(Path(source_path).read_bytes()).hexdigest()
    manifest['timing_join_sha256'] = hashlib.sha256(f[KEY+['timestamp_s','timing_source']].to_csv(index=False).encode()).hexdigest()
    manifest['corrections_sha256'] = hashlib.sha256(result['corrections_audit'].to_csv(index=False).encode()).hexdigest()
    (out/'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return summary


def plot_sequence(frames, sequence_id, camera_id='cam0', person_id='single', output=None):
    """Feature traces. Posture code 0 is displayed as transition, never as a predicted fall."""
    import matplotlib.pyplot as plt
    d = frames.loc[frames.sequence_id.eq(sequence_id) & frames.camera_id.eq(camera_id)
                   & frames.person_id.eq(person_id)].sort_values('frame_id')
    if d.empty:
        raise ValueError('Sequence/person not found.')
    fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True, constrained_layout=True)
    for ax, cols, ylabel in zip(axes[:4], [['torso_angle_deg'], ['hip_y_speed_h_s','head_y_speed_h_s'],
                               ['ground_run_s'], ['kp_visible_frac']],
                               ['Torso angle (degrees)', 'Vertical speed (heights/s)', 'Horizontal-posture run (s)', 'Visible joint fraction']):
        for c in cols:
            ax.plot(d.timestamp_s, d[c], label=c)
        ax.set_ylabel(ylabel)
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(alpha=.2)
    axes[4].step(d.timestamp_s, pd.to_numeric(d.target_frame, errors='coerce'), where='post', label='fall_target per frame (1=FALLING only)')
    state_code = d.state_target.map({'NORMAL':0, 'RECOVERED':0, 'FALLING':1, 'FALLEN':2, 'UNKNOWN':np.nan})
    axes[4].step(d.timestamp_s, state_code, where='post', label='state: NORMAL=0, FALLING=1, FALLEN=2')
    axes[4].set_ylabel('Frame label')
    axes[4].set_yticks([0,1,2], ['NORMAL / target 0','FALLING / target 1','FALLEN / target 0'])
    axes[4].set_xlabel('Time (s); check timing_source in manifest')
    axes[4].legend(fontsize=8)
    fig.suptitle(f'{sequence_id} / {camera_id} / {person_id} — feature QA, not model predictions')
    if output:
        fig.savefig(output, dpi=140)
    return fig


def main():
    parser = argparse.ArgumentParser(description="Build Stage 3 windows from frame keypoints.")
    parser.add_argument("--keypoints", required=True, type=Path, help="Frame-level keypoint CSV")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--overrides", type=Path, help="Optional reviewed label corrections CSV")
    parser.add_argument("--fps", type=float, help="Nominal FPS when timestamp_s is absent")
    args = parser.parse_args()
    config = Config(fps=args.fps)
    keypoints = pd.read_csv(args.keypoints)
    overrides = pd.read_csv(args.overrides) if args.overrides else None
    result = make_dataset(keypoints, config, overrides)
    print(json.dumps(export_dataset(result, args.output, config, args.keypoints), indent=2))


if __name__ == "__main__":
    main()
