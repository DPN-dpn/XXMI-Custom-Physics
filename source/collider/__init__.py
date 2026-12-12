from . import data
from . import operators
from . import display
from . import panel

modules = [
    data,
    operators,
    display,
    panel,
]


def register():
    for mod in modules:
        if hasattr(mod, "register"):
            mod.register()


def unregister():
    for mod in reversed(modules):
        if hasattr(mod, "unregister"):
            mod.unregister()
