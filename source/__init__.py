from . import utils
from . import properties
from .core import weight_storage
from . import bone
from . import rigid
from . import collider
from . import simulation
from . import injector
from . import updater

modules = [
    utils,
    properties,
    weight_storage,
    bone,
    rigid,
    collider,
    simulation,
    injector,
    updater,
]


def register():
    for mod in modules:
        if hasattr(mod, "register"):
            mod.register()


def unregister():
    for mod in reversed(modules):
        if hasattr(mod, "unregister"):
            mod.unregister()
