import os, sys
sys.path.insert(0, os.getcwd())
from types import SimpleNamespace
from source.injector.srmi import export_vertex_physics_config_srmi
from source.injector.buffer_io import _export_physics_state_buf

class DummyProps:
    strength = 1.0
    speed = 1.1
    damping = 0.85
    inertia = 1.2
    idle_motion = 0.4
    falloff_power = 1.0
    bone_items = [
        SimpleNamespace(name=name, bone_type="MORPH")
        for name in ("Right", "Left")
    ]

props = DummyProps()
custom_physics_dir = "samples/Archer - 복사본/CustomPhysics"
vertex_count = 74422

# Bone 0 (Right): 24130, Bone 1 (Left): 23379
# In SRMI shader: L = 23379, R = 24130
export_vertex_physics_config_srmi(custom_physics_dir, 0, vertex_count, props, 1.0, root_indices=[24130, 23379])
_export_physics_state_buf(custom_physics_dir, 0, len(props.bone_items))

print("Updated CustomPhysicsConfig_0.buf and CustomPhysicsState_0.buf with independent left/right anchors!")
