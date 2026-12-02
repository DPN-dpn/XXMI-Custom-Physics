# 모드 주입과 버퍼 형식

## ZZMI와 SRMI

애드온은 지정한 INI에서 Position 리소스를 찾습니다. `vb0 = Resource…`, `vb0 = ref Resource…`, `vb0 = copy Resource…`를 처리합니다. Position 버퍼는 정점당 40바이트를 기준으로 해석합니다. Blender 메쉬로부터 버퍼 정합 변환을 찾고, 직접 정점 일치와 좌표 매칭으로 웨이트를 옮깁니다. 메쉬 위치 비교에는 0인 웨이트도 사용합니다. 등록 영역이 있는 슬롯은 매칭 오차만 허용하고, 일반 보간은 레거시·수동 웨이트 경로에서 사용합니다.

| `CustomPhysics/` 파일 | 역할 |
| --- | --- |
| `CustomPhysicsMap_<idx>.buf` | 정점별 float32 웨이트 열 (N)개와 마지막 강체 플래그 |
| `CustomPhysicsConfig_<idx>.buf` | 정점 수와 본 수, 프리셋별 변형 설정. SRMI는 모션 설정도 포함 |
| `CustomPhysicsMotionConfig_<idx>.buf` | ZZMI의 모션 파라미터와 본별 앵커 |
| `CustomPhysicsState_<idx>.buf` | 초기화된 상태 버퍼. 본당 float4 8개, 추적용 추가 영역, 갈래형·와이드 사용 시 마디별 월드 상태·실시간 충돌체 저장 공간 |
| `CustomPhysicsTrack_<idx>.buf` | 추적에 쓸 웨이트 없는 정점 인덱스(액터·두부 삼각형)와 동일 버퍼 실시간 충돌체 버텍스 쌍 |
| `CustomPhysicsColTrack_<idx>.buf` | 분리 버퍼(`Body` 등)의 실시간 바디 충돌체 버텍스 쌍(충돌 판정 ON 시 생성) |
| `CustomPhysicsMorphFrames_<idx>.buf` | 모핑 본의 뿌리, 길이와 회전 방향 |
| `CustomPhysicsChainFrames_<idx>.buf` | 본별 헤어 마디 좌표·드라이브 설정(본당 float4 9개) 및 자동 추출 충돌 구체(최대 12개) |
| `CustomPhysicsNativeSkin_<idx>_<n>.buf` | 헤어 슬롯에서 바닐라 웨이트 영향을 끈 경우에 생성되는 32바이트 Blend 대체 버퍼 |
| `XXMI_Physics_Config.json` | 리그 좌표, 슬롯, 등록 정점, 강체(추종 본 지정 포함)와 편집용 파라미터 |

캐릭터 INI에서 상태와 설정을 바인딩한 뒤 `CustomPhysicsLib\ZZMI` 또는 `CustomPhysicsLib\SRMI` 네임스페이스의 셰이더를 호출합니다. 변형 패스는 `t57`로 모핑 프레임, `t58`로 헤어 체인을 읽습니다. 새 주입에는 라이브러리 셰이더가 복제되지 않습니다. [설정 레이아웃과 바인딩](../source/injector/shared_runtime.py) · [ZZMI](../source/injector/zzmi.py) · [SRMI](../source/injector/srmi.py)

여러 물리 버퍼가 함께 있는 모드(예: 바디 모핑 + 헤어 체인)는 헤어 체인이 포함된 버퍼를 `master_idx`로 우선 선택해 실제 머리·두피 정점으로 두부 추적을 수행합니다. SRMI는 `master_idx`의 드로우에서 `Travel`을 호출해 캐릭터 이동 속도와 메쉬 월드 변환(`ObjectToWorld`)을 상태 버퍼에 기록하고, `master_idx`에서만 `Track`·`Motion`을 실행합니다(비-마스터 물리 버퍼는 `Deform`만 실행). **헤어-바디 충돌 판정** 옵션이 켜져 있으면 분리 버퍼(`Body` 등) 드로우에 `CommandListPhysicsBodyCol_*`가 추가되어 `vs-cb1` 기준 월드 좌표 충돌체를 매 프레임 갱신합니다.

헤어 슬롯의 **바닐라 웨이트 영향**을 끄면 지배적인 커스텀 웨이트가 그 슬롯에 속한 정점만 별도 Blend 버퍼로 내보냅니다. 뿌리 주변 원본 웨이트로 지지 본을 찾고, 영향이 겹칠 때는 가장 큰 정규화 웨이트를 비교합니다. 동률이면 원본 스키닝을 유지합니다. 커스텀 물리 ON 분기에서만 ZZMI의 `vb2` 또는 SRMI의 `vb2`·`Resource\SRMI\BlendBuffer`를 교체합니다. [헤어 스키닝 바인딩](../source/injector/native_skinning.py)

## GIMI

`PhysicsData/`에 편집 설정과 Position 리소스별 프로필을 저장합니다. 의상 조건에 따라 Position과 인덱스 버퍼를 찾아 프로필을 분리하고, 가슴 본의 뿌리 회전을 위해 `RootFrames.buf`를 포함합니다. 웨이트, 레스트 프레임, 기울기, 상태 데이터는 `CustomPhysicsRuntime`에 전달됩니다. 이 내보내기는 런타임 API 1과 뿌리 회전을 제공하는 기능 수준 4 이상을 사용합니다. 포함된 라이브러리는 기능 수준 5입니다. [GIMI 프로필과 어댑터](../source/injector/gimi.py) · [Blender 내보내기](../source/injector/gimi_blender.py)

## 토글, 재주입, 원복

- **토글**은 주입 패널에서 키를 고르며 기본은 `h`입니다. ZZMI와 SRMI의 상태 알림은 `ShaderFixes/help.ini`의 텍스트 렌더러를 호출합니다. SRMI는 주입한 구성에 토글 섹션을 생성합니다.
- **재주입**은 생성 마커와 보존한 원래 바인딩을 기준으로 INI를 다시 구성합니다. 여러 캐릭터 모드가 같은 라이브러리를 사용합니다.
- **ZZMI·SRMI 원복**은 생성 마커를 정리하거나 `.ini.bak`을 사용합니다. 캐릭터의 `CustomPhysics/`와 알려진 루트 생성 파일도 정리합니다.
- **GIMI 원복**은 생성한 INI 구문을 제거합니다. 프로필 데이터와 백업은 `PhysicsData/`에 남습니다.

## 다시 불러오기

INI와 저장된 설정에서 본 타입·프리셋, 정점 범위, 모핑 파라미터와 리그의 뿌리·끝 좌표를 읽습니다. 정점 웨이트 버퍼가 있으면 각 본의 열과 강체 플래그를 복원합니다. 예전 게임 식별자 `ZZZ`와 `HSR`은 각각 ZZMI와 SRMI로 읽습니다. 현재 모드 설정의 본 기록에는 모든 부모·연결 정보가 포함되지 않으므로 헤어 체인을 편집하고 재주입할 때는 원본 Blender 리그를 사용합니다. [복원 로더](../source/injector/loader.py)
