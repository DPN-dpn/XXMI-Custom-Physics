# XXMI Custom Physics 공용 런타임

각 게임의 런타임은 `runtime-mods/<게임>/<Mods에 설치할 폴더>/`에서 관리합니다. 릴리스 ZIP은 게임별로 생성되며 각 ZIP은 해당 게임의 Mods 폴더에 풉니다.

| 게임 | Mods 아래 설치 폴더 |
| --- | --- |
| ZZMI | `CustomPhysicsLib(ZZMI)` |
| SRMI | `CustomPhysicsLib(SRMI)` |
| GIMI | `CustomPhysicsLib(GIMI)` |

이미 설치했다면 기존 라이브러리 폴더를 새 이름으로 바꾸거나 교체해 게임별로 하나만 유지합니다. 캐릭터 모드의 INI 네임스페이스는 동일하므로 폴더 이름만 변경할 때는 재주입이 필요 없습니다.

ZZMI와 SRMI의 V1 런타임은 캐릭터 INI가 바인딩한 설정, 웨이트, 상태 버퍼를 사용합니다. ZZMI와 SRMI의 라이브러리는 Blender에서 `blender --background --python-exit-code 1 --python scripts/build_runtimes.py`로 재생성합니다. 설정 버퍼의 호환성이 바뀌면 런타임 네임스페이스와 해당 게임의 주입 코드를 함께 갱신합니다.

ZZMI와 SRMI의 `Track.hlsl`은 물리 웨이트가 없는 스키닝 정점 세 개로 기준 위치와 방향을 계산합니다. `Motion.hlsl`은 이 움직임에서 추정한 이동·회전 성분을 완화하면서 각 본의 앵커 변위를 유지합니다. 유효한 추적값이 없으면 앵커 변위만 사용합니다. 이 기능을 적용하려면 라이브러리를 갱신하고 캐릭터 모드를 다시 주입합니다.

ZZMI는 추가로 드로우의 `vs-cb1`에서 오브젝트 변환과 역변환을 검사하고, 유효한 매트릭스가 연속해서 잡힐 때만 오브젝트 이동·회전 성분을 더합니다. 이 레이아웃은 세스의 Frame Analysis에서 확인했습니다.

GIMI 런타임은 프로젝트에 제공된 `Custom-Physics-Mod-v1.0.25.zip`의 `Runtime.ini`와 셰이더 세 개로 구성됩니다. API 1 및 기능 수준 5를 제공하며, `Track.hlsl`은 캐릭터의 실시간 움직임을 추적합니다.
