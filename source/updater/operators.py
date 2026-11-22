import bpy
from bpy.types import Operator
import urllib.request
import json
import os
import zipfile
import shutil
import tempfile

GITHUB_REPO_URL = "https://github.com/DPN-dpn/XXMI-Custom-Physics"
GITHUB_API_LATEST_URL = "https://api.github.com/repos/DPN-dpn/XXMI-Custom-Physics/releases/latest"
ADDON_ASSET_NAME = "XXMI-Custom-Physics.zip"
RUNTIME_ASSET_NAMES = {
    game: f"XXMI-Custom-Physics-Runtime-{game}.zip"
    for game in ("ZZMI", "SRMI", "GIMI")
}


def _redraw_ui_regions(context):
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                for region in area.regions:
                    if region.type == "UI":
                        region.tag_redraw()


class XXMI_PHYS_OT_check_update(Operator):
    bl_idname = "xxmi_phys.check_update"
    bl_label = "업데이트 체크"
    bl_description = "XXMI Custom Physics 최신 릴리스 버전이 있는지 확인합니다"

    def execute(self, context):
        try:
            with urllib.request.urlopen(GITHUB_API_LATEST_URL, timeout=5) as response:
                data = json.loads(response.read().decode())
                latest_version = data.get("tag_name", "").lstrip("v")
                context.scene["xxmi_phys_latest_version"] = latest_version

                from ... import bl_info

                current_version = ".".join(map(str, bl_info["version"]))
                context.scene["xxmi_phys_current_version"] = current_version
                context.scene["xxmi_phys_show_restart"] = False
                if latest_version and latest_version != current_version:
                    context.scene["xxmi_phys_update_available"] = True
                    self.report(
                        {"INFO"}, f"업데이트 가능: {current_version} → {latest_version}"
                    )
                else:
                    context.scene["xxmi_phys_update_available"] = False
                    self.report({"INFO"}, "최신 버전입니다.")
        except Exception as e:
            context.scene["xxmi_phys_update_available"] = False
            self.report({"ERROR"}, f"업데이트 확인 실패: {e}")

        _redraw_ui_regions(context)
        return {"FINISHED"}


class XXMI_PHYS_OT_do_update(Operator):
    bl_idname = "xxmi_phys.do_update"
    bl_label = "업데이트"
    bl_description = "애드온을 최신 버전으로 자동 다운로드 및 업데이트합니다"

    def execute(self, context):
        temp_dir = None
        try:
            with urllib.request.urlopen(GITHUB_API_LATEST_URL, timeout=5) as response:
                data = json.loads(response.read().decode())
                assets = data.get("assets", [])
                zip_name = ADDON_ASSET_NAME
                zip_url = next(
                    (asset.get("browser_download_url") for asset in assets
                     if asset.get("name") == zip_name),
                    None,
                )
                if not zip_url:
                    self.report({"ERROR"}, "릴리스 zip 파일을 찾을 수 없습니다.")
                    return {"CANCELLED"}

            addon_name = os.path.splitext(zip_name)[0]

            # 현재 실행 중인 애드온의 실제 루트 폴더(source/updater/operators.py 상위 3단계)를 정확히 지정
            addon_dir = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )

            temp_dir = tempfile.mkdtemp(prefix="xxmi_phys_update_")
            zip_path = os.path.join(temp_dir, zip_name or "update.zip")
            urllib.request.urlretrieve(zip_url, zip_path)

            extract_dir = os.path.join(temp_dir, "extracted")
            os.makedirs(extract_dir, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(extract_dir)

            entries = os.listdir(extract_dir)
            if not entries:
                raise Exception("압축을 풀었으나 내부에 항목이 없습니다.")

            new_addon_src = None
            if os.path.isfile(os.path.join(extract_dir, "__init__.py")) and os.path.isdir(os.path.join(extract_dir, "source")):
                new_addon_src = extract_dir
            else:
                for root, dirs, files in os.walk(extract_dir):
                    if "__init__.py" in files and "source" in dirs:
                        new_addon_src = root
                        break

            if not new_addon_src:
                self.report(
                    {"ERROR"}, f"새 버전 애드온 폴더({addon_name})를 찾지 못했습니다."
                )
                shutil.rmtree(temp_dir, ignore_errors=True)
                return {"CANCELLED"}

            if os.path.exists(addon_dir):
                for name in os.listdir(addon_dir):
                    target = os.path.join(addon_dir, name)
                    try:
                        if os.path.isfile(target) or os.path.islink(target):
                            os.remove(target)
                        elif os.path.isdir(target):
                            shutil.rmtree(target)
                    except Exception as e:
                        self.report({"ERROR"}, f"{target} 삭제 실패: {e}")
                        shutil.rmtree(temp_dir, ignore_errors=True)
                        return {"CANCELLED"}

            for name in os.listdir(new_addon_src):
                src = os.path.join(new_addon_src, name)
                dst = os.path.join(addon_dir, name)
                try:
                    shutil.move(src, dst)
                except Exception as e:
                    self.report({"ERROR"}, f"{src} 이동 실패: {e}")
                    shutil.rmtree(temp_dir, ignore_errors=True)
                    return {"CANCELLED"}

            if os.path.exists(zip_path):
                os.remove(zip_path)
            shutil.rmtree(temp_dir, ignore_errors=True)

            self.report({"WARNING"}, "블렌더를 재시작해 애드온을 새로고침해 주세요.")
            context.scene["xxmi_phys_show_restart"] = True
            _redraw_ui_regions(context)
            return {"FINISHED"}

        except Exception as e:
            if temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)
            self.report({"ERROR"}, f"업데이트 실패: {e}")
            context.scene["xxmi_phys_show_restart"] = False
            return {"CANCELLED"}


class XXMI_PHYS_OT_download_runtime(Operator):
    bl_idname = "xxmi_phys.download_runtime"
    bl_label = "공용 물리 라이브러리 다운로드"
    bl_description = "최신 GitHub 릴리스에서 선택한 게임의 라이브러리 ZIP을 다운로드합니다"

    game: bpy.props.EnumProperty(
        items=[(game, game, "") for game in RUNTIME_ASSET_NAMES],
    )

    def execute(self, context):
        asset = RUNTIME_ASSET_NAMES[self.game]
        return bpy.ops.wm.url_open(
            url=f"{GITHUB_REPO_URL}/releases/latest/download/{asset}"
        )


class XXMI_PHYS_OT_open_github(Operator):
    bl_idname = "xxmi_phys.open_github"
    bl_label = "GitHub"
    bl_description = "XXMI Custom Physics의 GitHub 저장소 페이지를 엽니다"

    def execute(self, context):
        import webbrowser

        webbrowser.open(GITHUB_REPO_URL)
        self.report({"INFO"}, "XXMI-Custom-Physics GitHub 페이지를 엽니다.")
        return {"FINISHED"}


classes = (
    XXMI_PHYS_OT_check_update,
    XXMI_PHYS_OT_do_update,
    XXMI_PHYS_OT_download_runtime,
    XXMI_PHYS_OT_open_github,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass

