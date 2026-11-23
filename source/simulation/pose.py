"""Display the same swing used by the mesh preview on the physics rig."""

import bpy
from mathutils import Quaternion, Vector


def capture_pose(context, source_rig, names):
    # A detached display rig cannot move bone-parented objects or drive modifiers.
    rig = source_rig.copy()
    rig.data = source_rig.data.copy()
    rig.name = f"{source_rig.name} Preview"
    rig.animation_data_clear()
    matrix_world = source_rig.matrix_world.copy()
    rig.parent = None
    for constraint in list(rig.constraints):
        rig.constraints.remove(constraint)
    context.scene.collection.objects.link(rig)
    rig.matrix_world = matrix_world
    rig.hide_viewport = False
    rig.hide_set(False)
    rig.hide_select = True
    rig.hide_render = True
    rig.show_in_front = True
    rig.data.pose_position = "POSE"

    snapshots = {}
    for bone in rig.pose.bones:
        for constraint in list(bone.constraints):
            bone.constraints.remove(constraint)
        original = source_rig.pose.bones[bone.name]
        snapshots[bone.name] = (original.matrix.copy(), original.matrix_basis.copy())
        bone.matrix_basis = original.matrix_basis.copy()
    hidden = source_rig.hide_get()
    source_rig.hide_set(True)
    return rig, source_rig, snapshots, hidden


def update_pose(snapshot, transforms, game_axes, chain_poses):
    rig, _, snapshots, _ = snapshot
    world_matrix = rig.matrix_world
    world_basis = world_matrix.to_3x3()
    world_to_rig = world_basis.inverted_safe()
    pose_matrices = {}

    def pose_matrix(bone):
        if bone.name in pose_matrices:
            return pose_matrices[bone.name]
        original, basis = snapshots[bone.name]
        parent = bone.parent
        rest = bone.bone.matrix_local
        parent_args = {}
        if parent is not None:
            parent_args = dict(parent_matrix=pose_matrix(parent), parent_matrix_local=parent.bone.matrix_local)

        transform = transforms.get(bone.name)
        if bone.name in chain_poses:
            head, (x, y, z, w) = chain_poses[bone.name]
            rotation = world_to_rig @ Quaternion((w, x, y, z)).to_matrix() @ world_basis
            target = rotation.to_4x4() @ rest
            target.translation = world_matrix.inverted_safe() @ Vector(head)
            bone.matrix_basis = bone.bone.convert_local_to_pose(target, rest, invert=True, **parent_args)
        elif transform is None:
            target = bone.bone.convert_local_to_pose(basis, rest, **parent_args)
        else:
            x, y, z, w = transform[0]
            q = Quaternion((w, x, -z, y) if game_axes else (w, x, y, z))
            rotation = world_to_rig @ q.to_matrix() @ world_basis
            target = rotation.to_4x4() @ original
            target.translation = original.translation
            bone.matrix_basis = bone.bone.convert_local_to_pose(target, rest, invert=True, **parent_args)
        pose_matrices[bone.name] = target
        return target

    for name in (*transforms, *chain_poses):
        bone = rig.pose.bones.get(name)
        if bone is not None:
            pose_matrix(bone)


def restore_pose(snapshot):
    rig, source_rig, _, hidden = snapshot
    try:
        armature = rig.data
        bpy.data.objects.remove(rig, do_unlink=True)
        if armature.users == 0:
            bpy.data.armatures.remove(armature)
    except ReferenceError:
        pass
    try:
        source_rig.hide_set(hidden)
    except ReferenceError:
        pass
