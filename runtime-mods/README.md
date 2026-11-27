# 게임별 공용 물리 라이브러리

라이브러리 ZIP을 해당 게임의 `Mods` 폴더에 한 번 풉니다. 같은 게임의 캐릭터 모드는 이 라이브러리를 공유합니다.

| 게임 | Mods 아래 설치 폴더 | INI 네임스페이스 | GitHub 자산 |
| --- | --- | --- | --- |
| ZZMI | `CustomPhysicsLib(ZZMI)` | `XXMIPhysicsZZMIV1` | `XXMI-Custom-Physics-Runtime-ZZMI.zip` |
| SRMI | `CustomPhysicsLib(SRMI)` | `XXMIPhysicsSRMIV1` | `XXMI-Custom-Physics-Runtime-SRMI.zip` |
| GIMI | `CustomPhysicsLib(GIMI)` | `CustomPhysicsRuntime` | `XXMI-Custom-Physics-Runtime-GIMI.zip` |

기존 설치 폴더가 있다면 새 이름으로 바꾸거나 교체해 게임별로 한 사본만 유지합니다. 이름만 바꿀 때는 네임스페이스가 같아 캐릭터 모드를 재주입할 필요가 없습니다. 새 모핑 프레임이나 헤어 마디 데이터가 필요한 경우 애드온과 라이브러리를 갱신하고 캐릭터 모드를 다시 주입합니다.

## 실행 파일

각 폴더의 `Runtime.ini`가 `Track.hlsl`, `Motion.hlsl`, `Deform.hlsl`을 참조합니다. Track이 입력을 잡고 Motion이 상태를 갱신한 뒤 Deform이 캐릭터 모드에서 내보낸 웨이트와 본 데이터를 적용합니다.

ZZMI·SRMI는 모핑 뿌리 회전과 헤어 체인을 지원합니다. ZZMI는 호환되는 드로우 상수 버퍼에서 오브젝트 변환을 읽습니다. SRMI 헤어의 이동·회전 추적에는 `Travel.hlsl`을 포함한 공용 라이브러리와 해당 호출 및 확장 상태 버퍼를 내보내는 애드온이 필요합니다. 기존 SRMI 헤어 모드는 라이브러리를 갱신한 뒤 다시 주입합니다. 게임별 검증 범위는 [검증 현황](../docs/PHYSICS_AND_SHADERS.md#검증-현황)을 참고하세요. GIMI 라이브러리는 제공받은 `Custom-Physics-Mod-v1.0.25.zip`의 실행 파일을 사용하며, API 1과 기능 수준 5를 제공합니다. 현재 GIMI 애드온 내보내기에는 가슴 모핑이 연결되어 있습니다.

## 개발 및 배포

ZZMI·SRMI 생성 소스를 수정했으면 저장소 루트에서 라이브러리를 다시 생성합니다.

```sh
blender --background --factory-startup --python-exit-code 1 --python scripts/build_runtimes.py
python scripts/package_release.py build/release
```

패키징 스크립트는 Blender 애드온 ZIP과 게임별 라이브러리 ZIP을 따로 만듭니다. GitHub 릴리스를 게시하면 Actions가 해당 태그의 파일을 패키징해 같은 릴리스에 첨부합니다. 다운로드 버튼은 최신 릴리스의 해당 게임 ZIP을 브라우저로 엽니다. [생성 스크립트](../scripts/build_runtimes.py) · [릴리즈 워크플로](../.github/workflows/release-assets.yml)
