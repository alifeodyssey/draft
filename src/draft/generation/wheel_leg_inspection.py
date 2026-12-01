"""Geometric pose inspection for the documented Galileo X serial chain.

This is an explicit inspection tool, not a controller or a generator gate for
unrelated robots. Distances bypass MuJoCo's parent/grandparent contact filters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

import mujoco
import numpy as np


TOLERANCE = 2e-6  # six-significant-figure MJCF round-trip


@dataclass
class SittingInspection:
    report: dict
    fractions: np.ndarray
    qpos: np.ndarray


def validate_wheel_dimensions(params: dict) -> None:
    for name in ('wheel_radius', 'wheel_width', 'wheel_mass', 'assembly_clearance',
                 'sitting_lift_height'):
        value = float(params[name])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name}: expected a positive finite value')
    clearance = float(params['assembly_clearance'])
    if params['wheel_radius'] < params['j4_motor_r'] + clearance - TOLERANCE:
        raise ValueError('wheel_radius: wheel does not clear the J4 motor envelope')
    if params['wheel_width'] < params['j4_motor_L'] + 2 * clearance - TOLERANCE:
        raise ValueError('wheel_width: wheel does not contain the J4 motor envelope and clearance')


def sitting_path(model: mujoco.MjModel, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Level torso, contact FK first, then a smooth extra fold in the last 50 mm."""
    validate_wheel_dimensions(params)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'standing')
    if key < 0:
        raise ValueError('sitting inspection needs a standing keyframe')
    start = model.key_qpos[key].copy()
    legs = [leg['name'] for leg in params['_legs']]
    root = model.joint('torso_link_freejoint').qposadr[0]
    z0, ze = float(start[root + 2]), float(params['torso_lz']) / 2
    if z0 <= ze:
        raise ValueError('sitting path: standing torso is already at or below the floor')
    joints = {leg: [model.joint(f'{leg}_j{i}').id for i in (1, 2, 3, 4)] for leg in legs}
    jfirst = joints[legs[0]]
    a0, b0 = (float(start[model.jnt_qposadr[jfirst[i]]]) for i in (0, 2))
    ae, be = (math.radians(float(params[k])) for k in ('sitting_j1_deg', 'sitting_j3_deg'))
    if not all(math.isfinite(v) for v in (ae, be)):
        raise ValueError('sitting angles must be finite')
    cant = float(params['thigh_cant_rad'])
    upper, lower = (float(params[k]) for k in ('upper_leg_link_length', 'lower_leg_link_length'))
    offset, radius = float(params['j2_output_offset']), float(params['wheel_radius'])

    def contact_angle(height, knee):
        A = offset + upper * math.cos(cant) + lower * math.cos(cant + knee)
        B = upper * math.sin(cant) + lower * math.sin(cant + knee)
        norm = math.hypot(A, B)
        ratio = (height - radius) / norm if norm else math.inf
        if not math.isfinite(ratio) or abs(ratio) > 1 + 1e-9:
            raise ValueError(f'sitting path: contact FK has no solution at height {height:.6g} m')
        return math.atan2(B, A) - math.acos(max(-1.0, min(1.0, ratio)))

    if abs(contact_angle(z0, b0) - a0) > 1e-4:
        raise ValueError('sitting path: standing pose is not on the supported contact-FK branch')
    extra_fold = contact_angle(ze, be) - ae
    if extra_fold < 0:
        raise ValueError('sitting_j1_deg: endpoint would push wheels through the floor')

    def pose(t):
        z, knee = z0 + t * (ze - z0), b0 + t * (be - b0)
        u = min(1.0, max(0.0, (ze + params['sitting_lift_height'] - z)
                             / params['sitting_lift_height']))
        hip = contact_angle(z, knee) - u * u * (3 - 2 * u) * extra_fold
        qpos = start.copy()
        qpos[root:root + 7] = [0, 0, z, 1, 0, 0, 0]
        for leg in legs:
            for jid, value in zip(joints[leg], (hip, 0, knee, 0)):
                if model.jnt_limited[jid]:
                    lo, hi = model.jnt_range[jid]
                    if not lo - TOLERANCE <= value <= hi + TOLERANCE:
                        raise ValueError(f'sitting path: {model.joint(jid).name} position '
                                         f'{value:.6g} is outside range [{lo:.6g}, {hi:.6g}]')
                qpos[model.jnt_qposadr[jid]] = value
        return qpos

    count = max(2, math.ceil((z0 - ze) / 0.001), math.ceil(abs(be - b0) / math.radians(0.5)))
    times = np.linspace(0, 1, count + 1)
    for _ in range(20):
        poses = np.array([pose(float(t)) for t in times])
        adr = [model.jnt_qposadr[jid] for ids in joints.values() for jid in ids]
        angle_steps = np.max(np.abs(np.diff(poses[:, adr], axis=0)), axis=1)
        bad = angle_steps > math.radians(0.5) + 1e-12
        if not np.any(bad):
            return times, poses
        times = np.sort(np.concatenate([times, (times[:-1][bad] + times[1:][bad]) / 2]))
    raise ValueError('sitting path sampling did not converge')


def floor_gap(model: mujoco.MjModel, data: mujoco.MjData, gi: int) -> float:
    """Exact support height for the primitives/convex torso used by this model."""
    kind, size = model.geom_type[gi], model.geom_size[gi]
    rotation = data.geom_xmat[gi].reshape(3, 3)
    z = float(data.geom_xpos[gi, 2])
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        nz = float(rotation[2, 2])
        return z - size[0] * math.sqrt(max(0.0, 1 - nz * nz)) - size[1] * abs(nz)
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return z - size[0]
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return z - size[0] - size[1] * abs(float(rotation[2, 2]))
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return z - float(np.abs(rotation[2]) @ size)
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mid = model.geom_dataid[gi]
        lo, count = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
        verts = model.mesh_vert[lo:lo + count]
        return z + float(np.min(verts @ rotation[2]))
    raise ValueError(f'unsupported floor-distance geom: {model.geom(gi).name}')


def _bolted_pairs(model: mujoco.MjModel, legs: list[str]) -> dict[frozenset, str]:
    # Explicit physical seams only. In particular, wheel/thigh, wheel/shank and
    # shank/J3 pairs remain live even if the generated contact filters hide them.
    seams = [
        ('j1_housing_motor', 'j1_link_link', 'J1 output flange'),
        ('j1_link_motor', 'j2_link_link', 'J2 output flange'),
        ('j2_link_link', 'thigh_link_link', 'fixed canted mount'),
        ('thigh_link_motor', 'j3_output_link', 'J3 output flange'),
        ('j3_output_link', 'shank_link_link', 'rigid outboard corner'),
        ('shank_link_link', 'j4_housing_link', 'rigid distal corner'),
        ('j4_housing_link', 'wheel_geom', 'stationary shaft inside wheel hub proxy'),
        ('j4_housing_motor', 'wheel_geom', 'motor nested inside wheel hub proxy'),
    ]
    pairs = {frozenset((f'{leg}_{a}', f'{leg}_{b}')): why
             for leg in legs for a, b, why in seams}
    payload = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'top_payload_geom')
    if payload >= 0:
        torso = model.geom('torso_link_mesh').id
        if model.body_weldid[model.geom_bodyid[payload]] == model.body_weldid[model.geom_bodyid[torso]]:
            pairs[frozenset(('torso_link_mesh', 'top_payload_geom'))] = 'fixed payload mounting face'
    return pairs


def _clearance_geometries(model, seams):
    solids = [i for i in range(model.ngeom) if model.geom_contype[i] or model.geom_conaffinity[i]]
    solids = [i for i in solids if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_PLANE]
    pairs = [(a, b) for a, b in combinations(solids, 2)
             if model.geom_bodyid[a] != model.geom_bodyid[b]
             and frozenset((model.geom(a).name, model.geom(b).name)) not in seams]
    return solids, pairs


def inspect_sitting(model: mujoco.MjModel, params: dict,
                    *, raise_on_error: bool = True) -> SittingInspection:
    fractions, poses = sitting_path(model, params)
    data = mujoco.MjData(model)
    legs = [leg['name'] for leg in params['_legs']]
    seams = _bolted_pairs(model, legs)
    solids, pairs = _clearance_geometries(model, seams)
    wheels = [model.geom(f'{leg}_wheel_geom').id for leg in legs]
    torso = model.geom('torso_link_mesh').id
    minimum = {'parts': None, 'hardware_floor': None, 'wheel_floor': None, 'torso_floor': None}
    errors: list[str] = []

    def record(kind, gap, names, index):
        current = minimum[kind]
        if current is None or gap < current['distance_m']:
            minimum[kind] = {'distance_m': float(gap), 'geoms': names,
                             'sample': index, 'fraction': float(fractions[index]),
                             'qpos': poses[index].tolist()}

    for index, qpos in enumerate(poses):
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        for a, b in pairs:
            distance = mujoco.mj_geomDistance(model, data, a, b, 0.1, None)
            record('parts', distance, [model.geom(a).name, model.geom(b).name], index)
        for gi in solids:
            gap = floor_gap(model, data, gi)
            kind = 'torso_floor' if gi == torso else 'wheel_floor' if gi in wheels else 'hardware_floor'
            record(kind, gap, [model.geom(gi).name, 'floor'], index)
    clearance = float(params['assembly_clearance'])
    for kind, value in minimum.items():
        required = clearance if kind == 'parts' else 0.0
        if value is not None and value['distance_m'] < required - TOLERANCE:
            errors.append(f"{kind}: {' / '.join(value['geoms'])} distance "
                          f"{value['distance_m'] * 1000:.3f} mm at sample {value['sample']} "
                          f"is below {required * 1000:.3f} mm")
    adr = [model.jnt_qposadr[model.joint(f'{leg}_j{i}').id] for leg in legs for i in (1, 2, 3, 4)]
    report = {
        'valid': not errors, 'kind': 'geometry_only',
        'limitations': 'Sampled geometric path with late wheel lift; no stability, controller or load validation.',
        'samples': len(poses), 'tolerance_m': TOLERANCE,
        'max_joint_step_deg': float(np.degrees(np.max(np.abs(np.diff(poses[:, adr], axis=0))))),
        'max_base_step_m': float(np.max(np.abs(np.diff(poses[:, 2])))),
        'minimum': minimum, 'errors': errors,
        'intentional_seams': [{'geoms': sorted(pair), 'reason': reason} for pair, reason in seams.items()],
        'end_wheel_floor_gaps_m': {leg: floor_gap(model, data, gi) for leg, gi in zip(legs, wheels)},
        'end_torso_floor_gap_m': floor_gap(model, data, torso),
        'end_joint_degrees': {f'{leg}_j{i}': math.degrees(float(poses[-1, model.jnt_qposadr[jid]]))
                              for leg in legs for i in (1, 2, 3, 4)
                              for jid in [model.joint(f'{leg}_j{i}').id]},
    }
    if errors and raise_on_error:
        raise ValueError('sitting inspection failed: ' + '; '.join(errors))
    return SittingInspection(report, fractions, poses)


MATLAB_POSITION_TOLERANCE = 1e-4
MATLAB_AXIS_TOLERANCE_DEG = 0.1
MATLAB_ANGLE_TOLERANCE = 1e-5  # radians, allowing for MJCF serialization
MATLAB_CLEARANCE_MARGIN = 0.002


def _reference_vector(value, length, label):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (length,) or not np.isfinite(vector).all():
        raise ValueError(f'{label}: expected {length} finite values')
    return vector


def inspect_matlab_keyframes(model: mujoco.MjModel, params: dict, overrides: dict) -> dict:
    """Reset both linked keyframes and compare compiled geometry with MATLAB FK."""
    version = overrides.get('matlab_exchange_version')
    if type(version) is not int or version != 1:
        raise ValueError('Expected a MATLAB exchange version 1 override')
    reference = overrides['_matlab_reference']
    legs = ['fl', 'fr', 'rl', 'rr']
    poses = ('standing', 'crouched')
    drives = {f'{leg}_j{j}_drive': f'{leg}_j{j}' for leg in legs for j in (1, 2, 3)}
    wheel_joints = [f'{leg}_j4' for leg in legs]
    errors = [f'{key}: generated parameters differ from the override'
              for key, value in overrides.items()
              if key != '_matlab_reference' and (key not in params or params[key] != value)]
    counts = {key: int(getattr(model, key)) for key in ('njnt', 'nq', 'nv', 'nu')}
    if tuple(counts.values()) != (17, 23, 22, 12):
        errors.append(f'Expected njnt/nq/nv/nu = 17/23/22/12; got {counts}')
    if {model.key(i).name for i in range(model.nkey)} != set(poses):
        errors.append('Expected exactly the standing and crouched keyframes')
    actual_drives = {}
    for i in range(model.nu):
        if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT:
            actual_drives[model.actuator(i).name] = model.joint(int(model.actuator_trnid[i, 0])).name
    if actual_drives != drives:
        errors.append('Actuators must target the twelve J1–J3 joints')

    joints = {f'{leg}_j{j}': model.joint(f'{leg}_j{j}').id for leg in legs for j in (1, 2, 3, 4)}
    passive = {}
    for name, jid in joints.items():
        if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
            errors.append(f'{name}: expected a hinge joint')
        if name in wheel_joints:
            dof = model.jnt_dofadr[jid]
            passive[name] = {'armature': float(model.dof_armature[dof]),
                             'damping': float(model.dof_damping[dof]),
                             'frictionloss': float(model.dof_frictionloss[dof])}
            if (model.jnt_limited[jid] or passive[name]['armature'] <= 0
                    or not math.isclose(passive[name]['damping'], params['j4_motor_damping'], abs_tol=TOLERANCE)
                    or not math.isclose(passive[name]['frictionloss'], params['j4_motor_friction'], abs_tol=TOLERANCE)):
                errors.append(f'{name}: expected an unlimited hinge retaining its motor loss and armature parameters')
        else:
            expected_range = _reference_vector(overrides[f'j{name[-1]}_range'], 2, name)
            if not model.jnt_limited[jid] or not np.allclose(
                    model.jnt_range[jid], expected_range, rtol=0, atol=MATLAB_ANGLE_TOLERANCE):
                errors.append(f'{name}: compiled range differs from MATLAB')
    root_joint = model.joint('torso_link_freejoint').id
    if model.jnt_type[root_joint] != mujoco.mjtJoint.mjJNT_FREE:
        errors.append('Expected a floating torso')

    draft_mass = float(model.body_mass.sum())
    matlab_mass = float(reference['total_mass_kg'])
    if (not math.isfinite(matlab_mass) or matlab_mass <= 0
            or not math.isfinite(draft_mass) or draft_mass <= 0
            or not np.isfinite(model.body_inertia).all() or np.any(model.body_inertia < 0)):
        raise ValueError('Expected positive mass and finite, nonnegative inertias')
    expected_radius = float(reference['wheel_radius_m'])
    expected_width = float(reference['wheel_width_m'])
    if not all(math.isfinite(x) and x > 0 for x in (expected_radius, expected_width)):
        raise ValueError('Expected positive finite MATLAB wheel dimensions')

    floor = model.geom('floor').id
    if model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE or model.geom_pos[floor, 2] != 0:
        raise ValueError('Expected a floor plane at z=0 in scene.xml')
    torso = model.geom('torso_link_mesh').id
    torso_body = model.body('torso_link').id
    wheels = {leg: model.geom(f'{leg}_wheel_geom').id for leg in legs}
    seams = _bolted_pairs(model, legs)
    for leg in legs:
        # These exact connection envelopes already overlap in the MATLAB model.
        seams[frozenset((f'{leg}_thigh_link_motor', f'{leg}_shank_link_link'))] = 'J3 output attachment'
    solids, pairs = _clearance_geometries(model, seams)
    seam_pairs = [(sorted(pair), reason) for pair, reason in seams.items()]
    data = mujoco.MjData(model)
    report = {
        'kind': 'matlab_keyframe_geometry',
        'inventory': {**counts, 'keyframes': [model.key(i).name for i in range(model.nkey)],
                      'drive_targets': actual_drives, 'passive_wheel_joints': passive},
        'tolerances': {'position_m': MATLAB_POSITION_TOLERANCE, 'axis_deg': MATLAB_AXIS_TOLERANCE_DEG,
                       'joint_angle_rad': MATLAB_ANGLE_TOLERANCE, 'clearance_m': MATLAB_CLEARANCE_MARGIN},
        'mass': {'draft_kg': draft_mass, 'matlab_kg': matlab_mass,
                 'difference_kg': draft_mass - matlab_mass},
        'poses': {},
    }
    for name in poses:
        expected = reference['poses'][name]
        mujoco.mj_resetDataKeyframe(model, data, model.key(name).id)
        mujoco.mj_forward(model, data)
        state = {'base_position_m': data.xpos[torso_body].tolist(), 'joints': {}, 'wheels': {},
                 'draft_com_m': data.subtree_com[torso_body].tolist(),
                 'matlab_com_m': _reference_vector(expected['center_of_mass_m'], 3, name).tolist()}
        position = _reference_vector(expected['base_position_m'], 3, name)
        quaternion = _reference_vector(expected['base_quaternion_wxyz'], 4, name)
        if (np.linalg.norm(data.xpos[torso_body] - position) > MATLAB_POSITION_TOLERANCE
                or min(np.linalg.norm(data.xquat[torso_body] - quaternion),
                       np.linalg.norm(data.xquat[torso_body] + quaternion)) > MATLAB_ANGLE_TOLERANCE):
            errors.append(f'{name}: torso pose differs from MATLAB')

        for joint, jid in joints.items():
            source = expected['joints'][joint]
            center = _reference_vector(source['center_m'], 3, joint)
            axis = _reference_vector(source['axis'], 3, joint)
            if not math.isclose(float(np.linalg.norm(axis)), 1.0, abs_tol=1e-6):
                raise ValueError(f'{joint}: MATLAB reference axis must be a unit vector')
            expected_angle = float(source['angle_rad'])
            if not math.isfinite(expected_angle):
                raise ValueError(f'{joint}: MATLAB reference angle must be finite')
            angle = float(data.qpos[model.jnt_qposadr[jid]])
            center_error = float(np.linalg.norm(data.xanchor[jid] - center))
            axis_error = math.degrees(math.atan2(np.linalg.norm(np.cross(data.xaxis[jid], axis)),
                                                 float(data.xaxis[jid] @ axis)))
            angle_error = abs(angle - expected_angle)
            state['joints'][joint] = {'center_m': data.xanchor[jid].tolist(),
                                      'axis': data.xaxis[jid].tolist(),
                                      'angle_deg': math.degrees(angle), 'angle_error_rad': angle_error,
                                      'center_error_m': center_error, 'axis_error_deg': axis_error}
            if (center_error > MATLAB_POSITION_TOLERANCE or axis_error > MATLAB_AXIS_TOLERANCE_DEG
                    or angle_error > MATLAB_ANGLE_TOLERANCE):
                errors.append(f'{name}/{joint}: position, directed axis or angle differs from MATLAB')
            if model.jnt_limited[jid]:
                lo, hi = model.jnt_range[jid]
                if not lo - TOLERANCE <= angle <= hi + TOLERANCE:
                    errors.append(f'{name}/{joint}: keyframe angle is outside limits')

        for leg, gid in wheels.items():
            center = data.geom_xpos[gid]
            site = data.site_xpos[model.site(f'{leg}_wheel_center').id]
            motor = data.geom_xpos[model.geom(f'{leg}_j4_housing_motor').id]
            housing = data.xpos[model.body(f'{leg}_j4_housing').id]
            center_error = float(np.linalg.norm(center - _reference_vector(
                expected['wheel_centers_m'][leg], 3, leg)))
            gap = float(floor_gap(model, data, gid))
            radius, half_width = map(float, model.geom_size[gid, :2])
            state['wheels'][leg] = {'center_m': center.tolist(), 'center_error_m': center_error,
                                    'floor_gap_m': gap, 'radius_m': radius, 'width_m': 2 * half_width}
            if (model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_CYLINDER
                    or abs(radius - expected_radius) > MATLAB_POSITION_TOLERANCE
                    or abs(2 * half_width - expected_width) > MATLAB_POSITION_TOLERANCE
                    or center_error > MATLAB_POSITION_TOLERANCE or abs(gap) > MATLAB_POSITION_TOLERANCE
                    or np.linalg.norm(site - center) > MATLAB_POSITION_TOLERANCE
                    or np.linalg.norm(motor - center) > MATLAB_POSITION_TOLERANCE
                    or (1 if leg.endswith('l') else -1) * (center[1] - housing[1]) <= 0
                    or not ((model.geom_contype[gid] & model.geom_conaffinity[floor])
                            or (model.geom_conaffinity[gid] & model.geom_contype[floor]))):
                errors.append(f'{name}/{leg}: wheel geometry, mounting or floor contact differs from the design')

        hardware_distance, hardware_name = min((floor_gap(model, data, i), model.geom(i).name)
                                               for i in solids if i not in wheels.values())
        part_distance, part_a, part_b = min(
            (mujoco.mj_geomDistance(model, data, a, b, 0.1, None),
             model.geom(a).name, model.geom(b).name) for a, b in pairs)
        state['torso_floor_gap_m'] = float(floor_gap(model, data, torso))
        state['minimum_hardware_floor'] = {'distance_m': float(hardware_distance), 'geom': hardware_name}
        state['minimum_part_separation'] = {'distance_m': float(part_distance), 'geoms': [part_a, part_b]}
        state['assembly_seams'] = [
            {'geoms': geoms, 'reason': reason, 'distance_m': float(mujoco.mj_geomDistance(
                model, data, model.geom(geoms[0]).id, model.geom(geoms[1]).id, 0.1, None))}
            for geoms, reason in seam_pairs]
        if hardware_distance < MATLAB_CLEARANCE_MARGIN - TOLERANCE:
            errors.append(f'{name}/{hardware_name}: floor clearance is {hardware_distance * 1000:.3f} mm')
        if part_distance < MATLAB_CLEARANCE_MARGIN - TOLERANCE:
            errors.append(f'{name}/{part_a} / {part_b}: part clearance is {part_distance * 1000:.3f} mm')
        report['poses'][name] = state

    # Verify the compiled box and the physical gap between paired J1 shells.
    if model.geom_type[torso] != mujoco.mjtGeom.mjGEOM_MESH:
        raise ValueError('Expected the rectangular torso mesh')
    mesh_id = model.geom_dataid[torso]
    start = model.mesh_vertadr[mesh_id]
    count = model.mesh_vertnum[mesh_id]
    vertices = model.mesh_vert[start:start + count]
    size = np.ptp(vertices @ data.geom_xmat[torso].reshape(3, 3).T, axis=0)
    expected_size = [overrides[f'torso_l{axis}'] for axis in 'xyz']
    if count != 8 or not np.allclose(size, expected_size, rtol=0, atol=MATLAB_POSITION_TOLERANCE):
        errors.append('The compiled torso does not match the rectangular MATLAB envelope')
    report['torso_size_m'] = size.tolist()
    report['j1_motor_inner_clearance_m'] = {}
    for group, pair in [('front', ('fl', 'fr')), ('rear', ('rl', 'rr'))]:
        left, right = [model.geom(f'{leg}_j1_housing_motor').id for leg in pair]
        spacing = abs(data.geom_xpos[left, 1] - data.geom_xpos[right, 1])
        gap = float(spacing - model.geom_size[left, 1] - model.geom_size[right, 1])
        report['j1_motor_inner_clearance_m'][group] = gap
        if abs(gap - overrides['j1_motor_inner_clearance_m']) > MATLAB_POSITION_TOLERANCE:
            errors.append(f'{group}: J1 shell inner clearance differs from MATLAB')
    report['valid'] = not errors
    report['errors'] = errors
    return report
