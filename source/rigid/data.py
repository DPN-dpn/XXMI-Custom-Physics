import json


def get_rigid_data(item):
    """RigidItem의 JSON 문자열 데이터를 딕셔너리로 파싱합니다."""
    if not item or not item.data_json:
        return {}
    try:
        return json.loads(item.data_json)
    except Exception:
        return {}


def set_rigid_data(item, data):
    """RigidItem의 JSON 문자열 데이터를 갱신하고 정점 수를 동기화합니다."""
    if not item:
        return
    item.data_json = json.dumps(data)
    item.vert_count = sum(len(v) for v in data.values())


def get_rigid_target_bones(item):
    """강체 슬롯에 지정된 추종 본 슬롯 이름 목록을 반환합니다."""
    raw = getattr(item, "target_bones_json", "") if item else ""
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x) for x in parsed if str(x).strip()]
    except Exception:
        pass
    return []


def set_rigid_target_bones(item, bone_names):
    """강체 슬롯의 추종 본 슬롯 이름 목록을 저장합니다."""
    if not item:
        return
    seen = []
    for name in bone_names:
        s = str(name).strip()
        if s and s not in seen:
            seen.append(s)
    item.target_bones_json = json.dumps(seen, ensure_ascii=False)


def resolve_rigid_allowed_physical_bones(props, item, active_bones):
    """강체 슬롯이 영향을 받을 수 있는 실제 물리 본 이름 집합을 반환합니다."""
    if getattr(item, "follow_mode", "AUTO") != "CUSTOM":
        return set(active_bones)

    selected_slots = set(get_rigid_target_bones(item))
    if not selected_slots:
        return set()

    from ..core import get_bone_plugin

    active_set = set(active_bones)
    allowed = set()
    for slot in getattr(props, "bone_items", ()):
        if slot.name not in selected_slots:
            continue
        plugin = get_bone_plugin(slot.bone_type)
        for part in plugin.physical_items(slot):
            if part.name in active_set:
                allowed.add(part.name)
    # 직접 물리 본 이름이 저장된 경우(레거시/폴백)도 허용
    for name in selected_slots:
        if name in active_set:
            allowed.add(name)
    return allowed

