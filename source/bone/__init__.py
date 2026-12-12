import bpy
from . import ui_list
from . import normalize
from . import reorder
from . import operators
from . import panel
from .types import get_all_bone_plugin_operators

modules = [
    ui_list,
    normalize,
    reorder,
    operators,
    panel,
]


def register():
    for mod in modules:
        if hasattr(mod, "register"):
            mod.register()
    for op_cls in get_all_bone_plugin_operators():
        bpy.utils.register_class(op_cls)


def unregister():
    for op_cls in reversed(get_all_bone_plugin_operators()):
        try:
            bpy.utils.unregister_class(op_cls)
        except Exception:
            pass
    for mod in reversed(modules):
        if hasattr(mod, "unregister"):
            mod.unregister()
