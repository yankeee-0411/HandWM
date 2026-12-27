"""Conservative grasp checks: a bounce or an unsupported launch is not a lift."""
import numpy as np
from scipy.spatial.transform import Rotation


def wrist_relative_drift(rows):
    relative = []
    for row in rows:
        quat = np.asarray(row['wrist_quat'])
        rot = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        relative.append((np.asarray(row['object_pos']) - row['wrist_pos']) @ rot)
    relative = np.asarray(relative)
    return float(np.linalg.norm(relative - relative[0], axis=1).max())


def hand_supported_hold_metrics(records, initial_position, up, timestep, weight_n, window=1.):
    """Diagnose sustained hand support regardless of which digits bear the load."""
    if not records or window < .5:
        raise ValueError('final hold requires records and at least half a second')
    tail = [r for r in records if r['phase'] == 'motion' and r['time'] > records[-1]['time']-window]
    if not tail:
        return dict(passed=False, reason='no final motion interval')
    heights = (np.array([r['object_pos'] for r in tail])-initial_position) @ up
    hand_up = min(r['hand_force_up_n'] for r in tail)
    table_up = max(abs(r['support_force_up_n']) for r in tail)
    speed = max(r['linear_speed_m_s'] for r in tail)
    spin = max(r['angular_speed_rad_s'] for r in tail)
    penetration = [max(0., -c['distance_m']) for r in tail for c in r['contacts'] if c['hand']]
    p95 = float(np.percentile(penetration, 95)) if penetration else None
    drift = wrist_relative_drift(tail)
    duration = len(tail)*timestep
    passed = (duration >= window-2*timestep and min(heights) >= .05 and hand_up >= .90*weight_n
              and table_up < .10*weight_n and speed < .01 and spin < .2
              and drift <= .02 and p95 is not None and p95 <= .003)
    return dict(passed=bool(passed), window_s=window, sampled_duration_s=duration,
                minimum_height_m=float(min(heights)), minimum_hand_up_force_n=float(hand_up),
                max_support_force_n=float(table_up), max_speed_m_s=float(speed),
                max_spin_rad_s=float(spin), relative_drift_m=drift, hand_contact_penetration_p95_m=p95)


def final_hold_metrics(records, initial_position, up, timestep, weight_n, window=1.):
    """Reject an earlier lift followed by a drop: score the final stable interval."""
    if not records or window < .5:
        raise ValueError('final hold requires records and at least half a second')
    tail = [r for r in records if r['phase'] == 'motion' and
            r['time'] > records[-1]['time']-window]
    if not tail:
        return dict(passed=False, reason='no final motion interval')
    grasp = grasp_metrics(tail, initial_position, up, timestep, weight_n)
    heights = (np.array([r['object_pos'] for r in tail])-initial_position) @ up
    support = max(abs(r['support_force_up_n']) for r in tail)
    speed = max(r['linear_speed_m_s'] for r in tail)
    spin = max(r['angular_speed_rad_s'] for r in tail)
    passed = (grasp['single_run_grasp_candidate'] and min(heights) >= .05
              and grasp['opposed_supported_lift_duration_s'] >= window-2*timestep
              and support < .1*weight_n and speed < .01 and spin < .2)
    return dict(passed=bool(passed), window_s=window, minimum_height_m=float(min(heights)),
                max_support_force_n=float(support), max_speed_m_s=float(speed),
                max_spin_rad_s=float(spin), grasp=grasp)


def grasp_metrics(records, initial_position, up, timestep, weight_n):
    rows = [r for r in records if r['phase'] == 'motion']
    heights = (np.array([r['object_pos'] for r in rows]) - initial_position) @ up
    grip = []
    penetration = []
    for row in rows:
        thumb, fingers = [], []
        for contact in row['contacts']:
            if not contact['hand']:
                continue
            penetration.append(max(0., -contact['distance_m']))
            if contact['normal_n'] < .05:
                continue
            normal = contact.get('normal_world')
            if normal is None:
                continue
            if contact['body'].startswith('hand_thumb'):
                thumb.append(normal)
            elif contact['body'].startswith(('hand_index', 'hand_middle', 'hand_ring', 'hand_pinky')):
                fingers.append(normal)
        grip.append(any(np.dot(a, b) < -.3 for a in thumb for b in fingers))
    qualified = (heights >= .05) & np.asarray(grip) & (
        np.array([abs(r['support_force_up_n']) for r in rows]) < .1 * weight_n)
    runs, start = [], None
    for i, flag in enumerate(np.r_[qualified, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i)); start = None
    best = max(runs, key=lambda x: x[1] - x[0], default=(0, 0))
    duration = (best[1] - best[0]) * timestep
    drift = None
    if best[1] > best[0] and all('wrist_quat' in r for r in rows[best[0]:best[1]]):
        drift = wrist_relative_drift(rows[best[0]:best[1]])
    p95 = float(np.percentile(penetration, 95)) if penetration else None
    passed = bool(duration >= .5 and drift is not None and drift <= .02 and p95 is not None and p95 <= .003)
    return dict(opposed_supported_lift_duration_s=duration, relative_drift_m=drift,
                hand_contact_penetration_p95_m=p95, single_run_grasp_candidate=passed,
                acceptance='pending_timestep_and_visual_validation' if passed else 'failed')
