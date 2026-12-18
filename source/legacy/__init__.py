"""
XXMI Custom Physics - Versioned Legacy Compatibility Package

구버전 `.blend` 씬 및 이미 주입된 구버전 캐릭터 모드와의 하위 호환을 위한 코드를
버전별로 격리해 보관합니다. 추후 특정 버전 이하 지원을 중단할 때 해당 모듈만 제거하면 됩니다.

- `v1_0_breast_compat`: v1.0.x 초기 2채널 가슴 전용 이름(`XXMI_Breast_Rig`, `XXMI_Breast_L`, `XXMI_Breast_R`) 호환
- `v1_2_loader_compat`: v1.2.x 이전 `XXMI_Physics_Config.json` 없는 인라인 HLSL 정규식 파서 & 2본 `Map.buf` 복원
- `v1_3_hair_compat`: v1.3.x 미만 Pre-XPBD 헤어 HLSL (`SimulateHairStrand`/`SimulateHairSheet`) 및 `hair_whip`/`hair_wave` 속성 호환
"""

from . import v1_0_breast_compat
from . import v1_2_loader_compat
from . import v1_3_hair_compat

__all__ = [
    "v1_0_breast_compat",
    "v1_2_loader_compat",
    "v1_3_hair_compat",
]
