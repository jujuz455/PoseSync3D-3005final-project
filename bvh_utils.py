"""
bvh_utils.py — MediaPipe Pose → BVH Export
============================================
Converts pose_data_json (stored in SQLite) to standard BVH format.
BVH is natively supported by Blender, Maya, Unity, and Unreal Engine.

Coordinate system:
  MediaPipe world: X right, Y down, Z toward camera
  BVH standard:    X right, Y up,   Z toward camera
  Conversion:      bvh = [mp.wx, -mp.wy, mp.wz]

Skeleton: CMU-style (16 joints + end sites)
Rotation: ZXY Euler angles (BVH default convention)
"""
import numpy as np
import io

# ── MediaPipe landmark indices ─────────────────────────────────────
_L = dict(
    nose=0,
    left_shoulder=11,  right_shoulder=12,
    left_elbow=13,     right_elbow=14,
    left_wrist=15,     right_wrist=16,
    left_hip=23,       right_hip=24,
    left_knee=25,      right_knee=26,
    left_ankle=27,     right_ankle=28,
    left_heel=29,      right_heel=30,
    left_foot=31,      right_foot=32,
)

# ── Skeleton definition ────────────────────────────────────────────
# Each bone: (name, parent, mp_from, mp_to, rest_dir_in_parent_frame)
# rest_dir: direction of bone in T-pose expressed in parent local frame (Y up)
_BONES = [
    # name              parent        from_idx   to_idx      rest_dir
    ('Hips',            None,         'left_hip','right_hip', None),          # root
    ('Spine',           'Hips',       'left_hip','left_shoulder', (0, 1, 0)),
    ('Neck',            'Spine',      'left_shoulder','nose',     (0, 1, 0)),
    ('Head',            'Neck',       'nose',    None,             (0, 1, 0)),  # end
    ('LeftShoulder',    'Spine',      'left_shoulder','left_elbow',(-1, 0, 0)),
    ('LeftArm',         'LeftShoulder','left_elbow','left_wrist', (-1, 0, 0)),
    ('LeftHand',        'LeftArm',    'left_wrist', None,          (-1, 0, 0)), # end
    ('RightShoulder',   'Spine',      'right_shoulder','right_elbow',(1, 0, 0)),
    ('RightArm',        'RightShoulder','right_elbow','right_wrist',(1, 0, 0)),
    ('RightHand',       'RightArm',   'right_wrist', None,          (1, 0, 0)), # end
    ('LeftUpLeg',       'Hips',       'left_hip','left_knee',    (0,-1, 0)),
    ('LeftLeg',         'LeftUpLeg',  'left_knee','left_ankle',  (0,-1, 0)),
    ('LeftFoot',        'LeftLeg',    'left_ankle','left_heel',  (0,-1, 0)),
    ('LeftToeBase',     'LeftFoot',   'left_heel','left_foot',   (0, 0, 1)),   # end
    ('RightUpLeg',      'Hips',       'right_hip','right_knee',  (0,-1, 0)),
    ('RightLeg',        'RightUpLeg', 'right_knee','right_ankle',(0,-1, 0)),
    ('RightFoot',       'RightLeg',   'right_ankle','right_heel',(0,-1, 0)),
    ('RightToeBase',    'RightFoot',  'right_heel','right_foot', (0, 0, 1)),   # end
]

# Bones whose to_idx is None → end site (no children)
_END_BONES = {'Head', 'LeftHand', 'RightHand', 'LeftToeBase', 'RightToeBase'}

# ── Math helpers ───────────────────────────────────────────────────
def _normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else np.array([0., 1., 0.])

def _rotation_between(a, b):
    """Rotation matrix that rotates unit vector a → b."""
    a, b = _normalize(np.array(a, float)), _normalize(np.array(b, float))
    axis = np.cross(a, b)
    sin_a = np.linalg.norm(axis)
    cos_a = float(np.dot(a, b))
    if sin_a < 1e-8:
        return np.eye(3) if cos_a > 0 else _rotation_axis_angle(
            _normalize(np.cross(a, [1,0,0] if abs(a[0])<0.9 else [0,1,0])), np.pi)
    return _rotation_axis_angle(_normalize(axis), np.arctan2(sin_a, cos_a))

def _rotation_axis_angle(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    t = 1 - c
    x, y, z = axis
    return np.array([
        [t*x*x+c,   t*x*y-s*z, t*x*z+s*y],
        [t*x*y+s*z, t*y*y+c,   t*y*z-s*x],
        [t*x*z-s*y, t*y*z+s*x, t*z*z+c  ],
    ])

def _mat_to_euler_zxy(R):
    """ZXY Euler angles (degrees) from rotation matrix — BVH convention."""
    # Rresult = Rz · Rx · Ry
    sy = np.clip(-R[2, 0], -1.0, 1.0)
    y  = np.arcsin(sy)
    if abs(sy) < 0.9999:
        x = np.arctan2(R[2, 1], R[2, 2])
        z = np.arctan2(R[1, 0], R[0, 0])
    else:
        x = np.arctan2(-R[1, 2], R[1, 1])
        z = 0.0
    return np.degrees(z), np.degrees(x), np.degrees(y)

def _mp_to_bvh(j):
    """MediaPipe world landmark dict → BVH 3-vector (Y up)."""
    return np.array([j.get('wx', j['x']), -j.get('wy', j['y']), j.get('wz', j.get('z', 0))], float)

def _midpoint(a, b):
    return (a + b) * 0.5

# ── Per-frame rotation solver ─────────────────────────────────────
def _solve_frame(joints):
    """
    Given 33 MediaPipe landmarks for one frame, return a dict:
        bone_name → (Zrot, Xrot, Yrot) in degrees
    Also returns hip world position (in meters, BVH coords).
    """
    # Build world-position lookup
    lm = {name: _mp_to_bvh(joints[idx]) for name, idx in _L.items()}

    # Hip root position (midpoint of hips)
    hip_pos = _midpoint(lm['left_hip'], lm['right_hip'])

    rotations = {}

    # World-space rotation matrix for each bone segment
    # We build a "local Y = bone direction" frame for each bone,
    # then express local rotation relative to parent's frame.

    bone_world_rot = {}  # bone_name → 3×3 world rotation matrix

    for bone_name, parent_name, from_key, to_key, rest_dir in _BONES:
        if bone_name == 'Hips':
            # Hip orientation: Y along spine, X along shoulder line
            spine_dir = _normalize(_midpoint(lm['left_shoulder'], lm['right_shoulder']) - hip_pos)
            shoulder_right = _normalize(lm['right_shoulder'] - lm['left_shoulder'])
            z_dir = _normalize(np.cross(shoulder_right, spine_dir))
            x_dir = _normalize(np.cross(spine_dir, z_dir))
            R = np.column_stack([x_dir, spine_dir, z_dir])
            bone_world_rot['Hips'] = R
            rotations['Hips_pos'] = hip_pos
            ez, ex, ey = _mat_to_euler_zxy(R)
            rotations['Hips'] = (ez, ex, ey)
            continue

        if to_key is None:
            # End bone — inherit parent rotation
            bone_world_rot[bone_name] = bone_world_rot.get(parent_name, np.eye(3)).copy()
            rotations[bone_name] = (0., 0., 0.)
            continue

        # Compute world-space bone direction
        if from_key in lm and to_key in lm:
            world_dir = _normalize(lm[to_key] - lm[from_key])
        elif from_key == 'left_hip':
            # Spine: hip centre → shoulder centre
            from_pos = _midpoint(lm['left_hip'], lm['right_hip'])
            to_pos   = _midpoint(lm['left_shoulder'], lm['right_shoulder'])
            world_dir = _normalize(to_pos - from_pos)
        elif from_key == 'left_shoulder' and to_key == 'nose':
            from_pos = _midpoint(lm['left_shoulder'], lm['right_shoulder'])
            to_pos   = lm['nose']
            world_dir = _normalize(to_pos - from_pos)
        else:
            world_dir = np.array(rest_dir, float)

        # Build world rotation for this bone (Y = bone direction)
        if rest_dir is not None:
            rest_np = np.array(rest_dir, float)
        else:
            rest_np = np.array([0., 1., 0.])

        # Parent world frame
        parent_world = bone_world_rot.get(parent_name, np.eye(3))

        # World-space rest direction = parent_world @ rest_dir_local
        world_rest = parent_world @ rest_np

        # Rotation from rest to current in world space
        R_delta_world = _rotation_between(world_rest, world_dir)

        # Current world rotation of this bone
        R_world = R_delta_world @ parent_world
        bone_world_rot[bone_name] = R_world

        # Local rotation = parent_world.T @ R_world
        R_local = parent_world.T @ R_world

        ez, ex, ey = _mat_to_euler_zxy(R_local)
        rotations[bone_name] = (ez, ex, ey)

    return rotations

# ── T-pose offset (approximate bone lengths in metres) ─────────────
_OFFSETS = {
    'Hips':         (0.0,   0.0,   0.0),
    'Spine':        (0.0,   0.10,  0.0),
    'Neck':         (0.0,   0.22,  0.0),
    'Head':         (0.0,   0.12,  0.0),
    'LeftShoulder': (-0.05, 0.18,  0.0),
    'LeftArm':      (-0.14, 0.0,   0.0),
    'LeftHand':     (-0.25, 0.0,   0.0),
    'RightShoulder':(0.05,  0.18,  0.0),
    'RightArm':     (0.14,  0.0,   0.0),
    'RightHand':    (0.25,  0.0,   0.0),
    'LeftUpLeg':    (-0.09,-0.05,  0.0),
    'LeftLeg':      (0.0,  -0.42,  0.0),
    'LeftFoot':     (0.0,  -0.40,  0.0),
    'LeftToeBase':  (0.0,   0.0,   0.15),
    'RightUpLeg':   (0.09, -0.05,  0.0),
    'RightLeg':     (0.0,  -0.42,  0.0),
    'RightFoot':    (0.0,  -0.40,  0.0),
    'RightToeBase': (0.0,   0.0,   0.15),
}

_SCALE = 100.0   # convert metres → centimetres for BVH

# ── BVH HIERARCHY block ─────────────────────────────────────────────
def _build_hierarchy():
    lines = ['HIERARCHY']

    def bone_block(name, depth):
        indent = '\t' * depth
        off = _OFFSETS[name]
        ox, oy, oz = [v * _SCALE for v in off]
        is_root = (name == 'Hips')
        is_end  = (name in _END_BONES)

        lines.append(f'{indent}{"ROOT" if is_root else "JOINT"} {name}')
        lines.append(f'{indent}{{')
        lines.append(f'{indent}\tOFFSET {ox:.4f} {oy:.4f} {oz:.4f}')
        if is_root:
            lines.append(f'{indent}\tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation')
        else:
            lines.append(f'{indent}\tCHANNELS 3 Zrotation Xrotation Yrotation')

        # Find children
        children = [b[0] for b in _BONES if b[1] == name]
        for child in children:
            bone_block(child, depth + 1)

        if is_end:
            end_off = (0.0, 0.10 * _SCALE, 0.0)
            lines.append(f'{indent}\tEnd Site')
            lines.append(f'{indent}\t{{')
            lines.append(f'{indent}\t\tOFFSET {end_off[0]:.4f} {end_off[1]:.4f} {end_off[2]:.4f}')
            lines.append(f'{indent}\t}}')

        lines.append(f'{indent}}}')

    bone_block('Hips', 0)
    return '\n'.join(lines)

# ── BVH MOTION block ───────────────────────────────────────────────
def _build_motion(frames_data, fps):
    good = [f for f in frames_data if f.get('joints') and len(f['joints']) == 33]
    if not good:
        return 'MOTION\nFrames: 0\nFrame Time: 0.033333\n'

    frame_time = 1.0 / fps
    lines = ['MOTION', f'Frames: {len(good)}', f'Frame Time: {frame_time:.6f}']

    # Channel order matches hierarchy
    _JOINT_ORDER = [
        'Hips',
        'Spine', 'Neck', 'Head',
        'LeftShoulder', 'LeftArm', 'LeftHand',
        'RightShoulder', 'RightArm', 'RightHand',
        'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase',
        'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase',
    ]

    for frame in good:
        try:
            rots = _solve_frame(frame['joints'])
        except Exception:
            rots = {}

        values = []
        for joint in _JOINT_ORDER:
            if joint == 'Hips':
                pos = rots.get('Hips_pos', np.zeros(3)) * _SCALE
                ez, ex, ey = rots.get('Hips', (0., 0., 0.))
                values += [f'{pos[0]:.4f}', f'{pos[1]:.4f}', f'{pos[2]:.4f}',
                           f'{ez:.4f}', f'{ex:.4f}', f'{ey:.4f}']
            else:
                ez, ex, ey = rots.get(joint, (0., 0., 0.))
                values += [f'{ez:.4f}', f'{ex:.4f}', f'{ey:.4f}']

        lines.append(' '.join(values))

    return '\n'.join(lines)

# ── Public API ─────────────────────────────────────────────────────
def pose_json_to_bvh(pose_data: dict, video_title: str = 'export') -> bytes:
    """
    Convert pose_data dict (from SQLite pose_data_json column) to BVH bytes.

    Args:
        pose_data: parsed JSON with keys fps, width, height, frames
        video_title: used in BVH comment header

    Returns:
        BVH file contents as bytes (UTF-8)
    """
    fps    = float(pose_data.get('fps', 15))
    frames = pose_data.get('frames', [])

    hierarchy = _build_hierarchy()
    motion    = _build_motion(frames, fps)

    header = (
        f'# BVH exported by PoseSync 3D\n'
        f'# Source: {video_title}\n'
        f'# Frames: {sum(1 for f in frames if f.get("joints"))}\n'
        f'# FPS: {fps}\n'
        f'# Import into Blender: File > Import > Motion Capture (.bvh)\n'
    )

    return (header + '\n' + hierarchy + '\n' + motion + '\n').encode('utf-8')
