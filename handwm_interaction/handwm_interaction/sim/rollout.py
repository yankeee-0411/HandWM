"""Force-limited rollout under a plan, state recording and outcome metrics."""
import mujoco
import numpy as np

from handwm_interaction.sim.controller import contact_observation
from handwm_interaction.sim.metrics import final_hold_metrics, grasp_metrics, hand_supported_hold_metrics
from handwm_interaction.sim.scene import hand_name

RECORD_INTERVAL = .005   # s


def phase_times(plan, cfg):
    """(lift_start, total_duration). Replay holds the last reference for
    lift_hold; replan holds, then lifts, then holds again."""
    if cfg['control'] == 'replay':
        lift_start = plan.close_duration+cfg['hold_before_lift']+cfg['feedforward_ramp']
        return lift_start, plan.close_duration+cfg['lift_hold']
    lift_start = (plan.approach_duration+plan.close_duration+cfg['hold_before_lift']
                  + cfg['feedforward_ramp'])
    return lift_start, lift_start + (cfg['lift_duration']+cfg['lift_hold'])


def rollout(m, d, plan, controller, hand_dofs, object_body, up, axis, cfg, renderer=None):
    """Integrate with full gravity. Returns a dict with the 5 ms records (rows,
    states, targets), tracking statistics and video frames."""
    replay = cfg['control'] == 'replay'
    lift_start, total_duration = phase_times(plan, cfg)
    lateral = cfg['lift_lateral'][0]*axis + cfg['lift_lateral'][1]*np.cross(up, axis)
    root = m.joint(hand_name('root'))
    qa, da = int(root.qposadr[0]), int(root.dofadr[0])
    initial = d.xpos[object_body].copy()
    initial_quat = d.xquat[object_body].copy()
    rows, states, recorded_targets = [], [], []
    video_frames, video_times = [], []
    if renderer:
        renderer.update_scene(d, camera='capture_cam')
        video_frames.append(renderer.render().copy())
        video_times.append(0.)
    max_torque = max_finger_error = max_wrist_error = 0.
    for step in range(round(total_duration/cfg['dt'])):
        mujoco.mj_forward(m, d)
        qref, vref = plan.trajectory.sample(d.time)
        acceleration = 0.
        if not replay and d.time >= lift_start:
            fraction = min(1., (d.time-lift_start)/cfg['lift_duration'])
            height = cfg['lift_height']*(3*fraction**2-2*fraction**3)
            speed = cfg['lift_height']*(6*fraction-6*fraction**2)/cfg['lift_duration']
            acceleration = cfg['lift_height']*(6-12*fraction)/cfg['lift_duration']**2 if fraction < 1 else 0.
            qref[qa:qa+3] += height*up + (3*fraction**2-2*fraction**3)*lateral
            vref[da:da+3] = speed*up + (6*fraction-6*fraction**2)/cfg['lift_duration']*lateral
        extra = np.zeros(m.nv)
        if plan.feedforward is not None:
            load = np.clip(((step+1)*cfg['dt']-plan.approach_duration-plan.close_duration)
                           / max(cfg['feedforward_ramp'], cfg['dt']), 0., 1.)
            extra += plan.feedforward * load * (1+acceleration/9.81)
        error, _ = controller.apply(d, qref, vref, extra)
        max_finger_error = max(max_finger_error, float(np.linalg.norm(error[6:].reshape(-1, 3), axis=1).max()))
        max_wrist_error = max(max_wrist_error, float(np.linalg.norm(error[:3])))
        mujoco.mj_step(m, d)
        max_torque = max(max_torque, float(np.linalg.norm(d.qfrc_actuator[hand_dofs[6:]].reshape(-1, 3), axis=1).max()))
        if any(d.warning[getattr(mujoco.mjtWarning, name)].number for name in
               ['mjWARN_BADQPOS', 'mjWARN_BADQVEL', 'mjWARN_BADQACC']):
            raise ValueError('unstable physics')
        if step % max(1, round(RECORD_INTERVAL/cfg['dt'])) == 0:
            mujoco.mj_forward(m, d)
            row = contact_observation(m, d, object_body, up)
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, object_body, velocity, 0)
            row.update(time=float(d.time), object_pos=d.xpos[object_body].tolist(),
                       object_quat=d.xquat[object_body].tolist(),
                       phase='motion' if replay or d.time > lift_start else 'static',
                       wrist_pos=d.xpos[m.body(hand_name('wrist')).id].tolist(),
                       wrist_quat=d.xquat[m.body(hand_name('wrist')).id].tolist(),
                       displacement_m=float(np.linalg.norm(d.xpos[object_body]-initial)),
                       rotation_error_deg=float(np.degrees(2*np.arccos(np.clip(abs(d.xquat[object_body] @ initial_quat), 0, 1)))),
                       linear_speed_m_s=float(np.linalg.norm(velocity[3:])),
                       angular_speed_rad_s=float(np.linalg.norm(velocity[:3])))
            rows.append(row); states.append(d.qpos.copy())
            recorded_targets.append(qref.copy())
        if renderer and step and step % max(1, round(1/(30*cfg['dt']))) == 0:
            renderer.update_scene(d, camera='capture_cam')
            video_frames.append(renderer.render().copy())
            video_times.append(float(d.time))
    return dict(rows=rows, states=states, targets=recorded_targets, initial_position=initial,
                video_frames=video_frames, video_times=video_times,
                max_actual_finger_torque_nm=max_torque,
                max_finger_error_deg=float(np.degrees(max_finger_error)), max_wrist_error_m=max_wrist_error)


def summarise(result, plan, m, object_body, up, cfg):
    """Outcome metrics of one rollout. They classify a single run; they are not
    a timestep-convergence or visual validation."""
    rows, initial = result['rows'], result['initial_position']
    replay = cfg['control'] == 'replay'
    lift_start, _ = phase_times(plan, cfg)
    full = [r for r in rows if r['time'] >= plan.approach_duration+plan.close_duration+cfg['feedforward_ramp']
            and r['phase'] == 'static']
    if replay:
        full = rows
    tail = [r for r in full if r['time'] >= lift_start-1.]
    if replay:
        tail = [r for r in rows if r['time'] >= rows[-1]['time']-1.]
    max_drift = max(r['displacement_m'] for r in full)
    mean_support = float(np.mean([abs(r['support_force_up_n']) for r in tail]))
    depths = [-c['distance_m'] for r in full for c in r['contacts'] if c['hand']]
    p95 = float(np.percentile(depths, 95)) if depths else None
    rotation = max(r['rotation_error_deg'] for r in full)
    speed = max(r['linear_speed_m_s'] for r in tail)
    spin = max(r['angular_speed_rad_s'] for r in tail)
    weight = float(m.body_mass[object_body]*9.81)
    step = max(1, round(RECORD_INTERVAL/cfg['dt']))*cfg['dt']
    summary = dict(
        max_displacement_full_gravity_m=max_drift,
        final_displacement_m=rows[-1]['displacement_m'],
        mean_hand_up_tail_n=float(np.mean([r['hand_force_up_n'] for r in tail])),
        mean_support_tail_n=mean_support, weight_n=weight, penetration_p95_m=p95,
        max_actual_finger_torque_nm=result['max_actual_finger_torque_nm'],
        max_finger_error_deg=result['max_finger_error_deg'], max_wrist_error_m=result['max_wrist_error_m'],
        max_rotation_error_deg=rotation, max_tail_speed_m_s=speed, max_tail_spin_rad_s=spin,
        holding_candidate=bool(max_drift < .02 and mean_support < .1 and p95 is not None
                               and p95 <= .003 and rotation < 15 and speed < .01 and spin < .2))
    summary['lift'] = grasp_metrics(rows, initial, up, step, weight)
    summary['lift']['max_height_m'] = float(max((np.asarray(r['object_pos'])-initial) @ up for r in rows))
    summary['final_lift_hold'] = final_hold_metrics(rows, initial, up, step, weight)
    summary['final_hand_supported_hold'] = hand_supported_hold_metrics(rows, initial, up, step, weight)
    return summary
