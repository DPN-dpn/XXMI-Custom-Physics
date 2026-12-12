"""Registered physics regions shared by preview and game exporters."""

import bpy
import numpy as np

from ..core import get_bone_plugin
from ..rigid.data import get_rigid_data
from ..utils import world_vertex_positions
from .data import get_bone_data, get_bone_item


# Match exported positions within float/coordinate conversion error only.
REGISTERED_POSITION_TOLERANCE = 0.00004
COINCIDENT_POSITION_TOLERANCE = 0.000001


class PhysicsRegions:
    def __init__(self, props, names):
        self.names = names
        self.positions = {}
        self.bone_keys = {}
        self.rigid_by_object = {}

        morph_registered_by_obj = {}
        morph_columns = set()
        for column, name in enumerate(names):
            item = get_bone_item(props, name)
            plugin = get_bone_plugin(getattr(item, "bone_type", "MORPH")) if item is not None else None
            by_object = get_bone_data(getattr(item, "region_owner", item))
            if not any(by_object.values()):
                continue
            if plugin is not None and plugin.is_morph_shell:
                morph_columns.add(column)
                for obj_name, indices in by_object.items():
                    if indices:
                        morph_registered_by_obj.setdefault(obj_name, set()).update(indices)

        for column, name in enumerate(names):
            item = get_bone_item(props, name)
            # A subchain may share its owner's registered region with neighboring chains.
            by_object = get_bone_data(getattr(item, "region_owner", item))
            if not any(by_object.values()):
                continue
            keys = self.bone_keys.setdefault(name, {})
            # Morph shells share cross-bone bridge and rigid-armor barrier weights across
            # vertices already registered to any morph bone, without expanding outside them.
            source_by_obj = morph_registered_by_obj if column in morph_columns else by_object
            from ..core import weight_storage
            for obj_name, indices in source_by_obj.items():
                obj = bpy.data.objects.get(obj_name)
                if obj is not None and obj.type == "MESH":
                    positions = self.position_keys(obj)
                    vg_name = f"XXMI_{name}"
                    if not weight_storage.has_group(obj, vg_name) and column < 2:
                        legacy = ("XXMI_Breast_L", "XXMI_Breast_R")[column]
                        if weight_storage.has_group(obj, legacy):
                            vg_name = legacy
                    weights_arr = weight_storage.read_weights(obj, [vg_name])[vg_name]
                    for index in indices:
                        if not 0 <= index < len(positions):
                            continue
                        key = positions[index]
                        weight = float(weights_arr[index])
                        keys[key] = max(weight, keys.get(key, 0.0))
        for item in props.rigid_items:
            for obj_name, indices in get_rigid_data(item).items():
                self.rigid_by_object.setdefault(obj_name, set()).update(indices)
        self.restricted_columns = tuple(i for i, name in enumerate(names) if name in self.bone_keys)

    def position_keys(self, obj):
        if obj.name not in self.positions:
            scaled = np.rint(world_vertex_positions(obj) / COINCIDENT_POSITION_TOLERANCE)
            self.positions[obj.name] = list(map(tuple, scaled.astype(np.int64)))
        return self.positions[obj.name]

    def mask(self, obj, columns, rigid_weights):
        rigid = np.asarray(rigid_weights) > 0.5
        if self.rigid_by_object:
            valid = [i for i in self.rigid_by_object.get(obj.name, ()) if 0 <= i < len(rigid)]
            permitted = np.zeros(len(rigid), dtype=bool)
            permitted[valid] = True
            rigid &= permitted

        columns = list(columns)
        if not self.restricted_columns:
            return columns, rigid
        positions = self.position_keys(obj)
        for index in self.restricted_columns:
            allowed = self.bone_keys[self.names[index]]
            registered = np.fromiter(
                (allowed.get(point, 0.0) for point in positions), dtype=np.float32, count=len(rigid),
            )
            columns[index] = np.where(rigid, columns[index], registered)
        return columns, rigid
