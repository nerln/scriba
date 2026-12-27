"""The signing script, run against small synthetic .app bundles.

`macapp/release/notarizza.sh` signs, notarizes and staples an app with a Developer
ID. The certificate does not exist yet, so the real mode cannot run here; what can
run is `--prova` (a dry run that ad-hoc signs a copy with the same hardened runtime
and the same checks) and `--controlla`. What these tests pin down is the part of the
script that is not about Apple's servers: that it stops, with a code and a message,
where a bad bundle would otherwise come out signed and broken.

The bundles are built here from a two-line C program, so nothing of anyone's app,
and nothing of anyone's recordings, is involved. The script path can be pointed at
another version with NOTARIZZA_SH, which is how a test is shown to fail without the
fix it covers.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "macapp" / "release"
SCRIPT = Path(os.environ.get("NOTARIZZA_SH", RELEASE / "notarizza.sh"))

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin"
    or not all(shutil.which(t) for t in ("codesign", "clang", "plutil")),
    reason="the signing script is macOS-only and needs codesign and clang",
)

AUDIO = "com.apple.security.device.audio-input"


def entitlements_file(path: Path, *keys: str) -> Path:
    body = "".join(f"<key>{k}</key><true/>" for k in keys)
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        f'<plist version="1.0"><dict>{body}</dict></plist>\n'
    )
    return path


def info_plist(path: Path, exe: str | None, ident: str, extra: str = "", kind: str = "APPL"):
    exe_key = f"<key>CFBundleExecutable</key><string>{exe}</string>" if exe else ""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        f"<plist version=\"1.0\"><dict>{exe_key}"
        f"<key>CFBundleIdentifier</key><string>{ident}</string>"
        f"<key>CFBundlePackageType</key><string>{kind}</string>{extra}</dict></plist>\n"
    )


@pytest.fixture(scope="session")
def binaries(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("binaries")
    (d / "m.c").write_text("int main(void){return 0;}\n")
    (d / "l.c").write_text("int f(void){return 1;}\n")
    subprocess.run(["clang", "-o", str(d / "exe"), str(d / "m.c")], check=True)
    subprocess.run(["clang", "-dynamiclib", "-o", str(d / "lib.dylib"), str(d / "l.c")], check=True)
    return {"exe": d / "exe", "dylib": d / "lib.dylib"}


MIC = "<key>NSMicrophoneUsageDescription</key><string>x</string>"


def make_app(base: Path, binaries, *, helper=False, xpc=False, framework=False,
             resources=None, script_exe=False, mic=True, sign=True) -> Path:
    """A bundle with a space in its name, signed ad hoc the way build.sh does."""
    app = base / "My App.app"
    (app / "Contents" / "MacOS").mkdir(parents=True)
    if script_exe:
        exe = app / "Contents" / "MacOS" / "My App"
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)
    else:
        shutil.copy(binaries["exe"], app / "Contents" / "MacOS" / "My App")
    info_plist(app / "Contents" / "Info.plist", "My App", "test.myapp", MIC if mic else "")
    if helper:
        h = app / "Contents" / "Library" / "LoginItems" / "My Helper.app"
        (h / "Contents" / "MacOS").mkdir(parents=True)
        shutil.copy(binaries["exe"], h / "Contents" / "MacOS" / "My Helper")
        info_plist(h / "Contents" / "Info.plist", "My Helper", "test.myapp.helper")
    if xpc:
        x = app / "Contents" / "XPCServices" / "Svc.xpc"
        (x / "Contents" / "MacOS").mkdir(parents=True)
        shutil.copy(binaries["exe"], x / "Contents" / "MacOS" / "Svc")
        info_plist(x / "Contents" / "Info.plist", "Svc", "test.myapp.svc", kind="XPC!")
    if framework:
        f = app / "Contents" / "Frameworks" / "Foo Kit.framework"
        (f / "Versions" / "A" / "Resources").mkdir(parents=True)
        shutil.copy(binaries["dylib"], f / "Versions" / "A" / "Foo Kit")
        info_plist(f / "Versions" / "A" / "Resources" / "Info.plist", "Foo Kit", "test.fookit", kind="FMWK")
        (f / "Versions" / "Current").symlink_to("A")
        (f / "Foo Kit").symlink_to("Versions/Current/Foo Kit")
        (f / "Resources").symlink_to("Versions/Current/Resources")
        shutil.copy(binaries["dylib"], app / "Contents" / "Frameworks" / "libbar.dylib")
    if resources:
        b = app / "Contents" / "Resources" / "My App_My App.bundle"
        b.mkdir(parents=True)
        (b / "dati.json").write_text("{}\n")
        if resources == "with-plist":
            info_plist(b / "Info.plist", None, "test.res", kind="BNDL")
    if sign:
        subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(app)],
                       capture_output=True)
    return app


@pytest.fixture
def ents(tmp_path) -> Path:
    return entitlements_file(tmp_path / "my ents.entitlements", AUDIO)


def run(tmp_path, *args, env=None):
    e = {**os.environ, "PROVA_DIR": str(tmp_path), "TMPDIR": str(tmp_path)}
    e.pop("DEVELOPER_ID", None)
    e.pop("NOTARY_PROFILE", None)
    e.pop("ENTITLEMENTS", None)
    e.update(env or {})
    return subprocess.run(["/bin/bash", str(SCRIPT), *map(str, args)],
                          capture_output=True, text=True, env=e, timeout=300)


def tree_state(app: Path) -> str:
    out = subprocess.run(
        f"find '{app}' -type f -exec shasum {{}} + | sort | shasum", shell=True,
        capture_output=True, text=True)
    return out.stdout


def entitlement_keys(path: Path) -> str:
    return subprocess.run(["codesign", "-d", "--entitlements", ":-", str(path)],
                          capture_output=True, text=True).stdout


def kept(result) -> Path:
    m = re.search(r"^TENUTO: (.+)$", result.stdout, re.M)
    assert m, result.stdout
    return Path(m.group(1))


# --- the good bundle ------------------------------------------------------------

def test_dry_run_passes_and_leaves_the_original_alone(tmp_path, binaries, ents):
    (tmp_path / "a").mkdir()
    app = make_app(tmp_path / "a", binaries, framework=True, helper=True, xpc=True)
    before = tree_state(app)
    r = run(tmp_path, "--prova", "--entitlements", ents, app)
    # A helper signed ad hoc by build.sh's --deep carries the app's entitlements; here it
    # was signed with none, so nothing stops the run.
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Prova superata" in r.stdout
    assert tree_state(app) == before


def test_dry_run_keeps_the_framework_symlinks(tmp_path, binaries, ents):
    (tmp_path / "a").mkdir()
    app = make_app(tmp_path / "a", binaries, framework=True)
    r = run(tmp_path, "--prova", "--tieni", "--entitlements", ents, app)
    assert r.returncode == 0, r.stdout + r.stderr
    copy = kept(r)
    assert (copy / "Contents/Frameworks/Foo Kit.framework/Versions/Current").is_symlink()


# --- stops that must stop -------------------------------------------------------

def test_get_task_allow_in_the_entitlements_exits_4(tmp_path, binaries):
    (tmp_path / "a").mkdir()
    app = make_app(tmp_path / "a", binaries)
    bad = entitlements_file(tmp_path / "bad.entitlements", AUDIO, "com.apple.security.get-task-allow")
    r = run(tmp_path, "--prova", "--entitlements", bad, app)
    assert r.returncode == 4
    assert "get-task-allow" in r.stderr


def test_a_developer_entitlement_is_refused_as_not_handled_here(tmp_path, binaries):
    (tmp_path / "a").mkdir()
    app = make_app(tmp_path / "a", binaries)
    bad = entitlements_file(tmp_path / "dev.entitlements", "com.apple.developer.team-identifier")
    r = run(tmp_path, "--prova", "--entitlements", bad, app)
    assert r.returncode == 4
    assert "non gestito da questo script" in r.stderr


def test_a_missing_microphone_description_exits_4(tmp_path, binaries, ents):
    (tmp_path / "a").mkdir()
    app = make_app(tmp_path / "a", binaries, mic=False)
    r = run(tmp_path, "--prova", "--entitlements", ents, app)
    assert r.returncode == 4
    assert "NSMicrophoneUsageDescription" in r.stderr


def test_an_unsigned_nested_macho_exits_5(tmp_path, binaries, ents):
    (tmp_path / "a").mkdir()
    app = make_app(tmp_path / "a", binaries, sign=False)
    subprocess.run(["codesign", "--force", "--sign", "-", "--options", "runtime",
                    "--entitlements", str(ents), str(app)], check=True, capture_output=True)
    assert run(tmp_path, "--controlla", "--ammetti-adhoc", app).returncode == 0
    tool = app / "Contents" / "Helpers" / "tool"
    tool.parent.mkdir()
    shutil.copy(binaries["exe"], tool)
    subprocess.run(["codesign", "--remove-signature", str(tool)], capture_output=True)
    r = run(tmp_path, "--controlla", "--ammetti-adhoc", app)
    assert r.returncode == 5
    assert "NON FIRMATO" in r.stdout


def test_a_switched_off_runtime_exits_5(tmp_path, binaries, ents):
    (tmp_path / "a").mkdir()
    app = make_app(tmp_path / "a", binaries, sign=False)
    subprocess.run(["codesign", "--force", "--sign", "-", "--entitlements", str(ents), str(app)],
                   check=True, capture_output=True)
    r = run(tmp_path, "--controlla", "--ammetti-adhoc", app)
    assert r.returncode == 5
    assert "HARDENED RUNTIME SPENTO" in r.stdout


def test_an_adhoc_app_does_not_pass_the_check_unless_told_to(tmp_path, binaries, ents):
    (tmp_path / "a").mkdir()
    app = make_app(tmp_path / "a", binaries, sign=False)
    subprocess.run(["codesign", "--force", "--sign", "-", "--options", "runtime",
                    "--entitlements", str(ents), str(app)], check=True, capture_output=True)
    r = run(tmp_path, "--controlla", app)
    assert r.returncode == 5
    assert "ad-hoc" in r.stderr


def test_real_mode_without_an_identity_exits_3(tmp_path, binaries):
    (tmp_path / "a").mkdir()
    app = make_app(tmp_path / "a", binaries)
    assert run(tmp_path, app).returncode == 3
    r = run(tmp_path, "--identita", "Apple Development: x (Y)", app)
    assert r.returncode == 3
    assert "Developer ID Application" in r.stderr


def test_bad_arguments_exit_2(tmp_path, binaries):
    (tmp_path / "a").mkdir()
    app = make_app(tmp_path / "a", binaries)
    assert run(tmp_path).returncode == 2
    assert run(tmp_path, "--tieni", app).returncode == 2
    assert run(tmp_path, "--entitlements-annidato", "Contents/Nope=-", "--prova", app).returncode == 2


def test_a_main_executable_that_is_not_a_macho_exits_2_with_a_message(tmp_path, binaries):
    (tmp_path / "a").mkdir()
    app = make_app(tmp_path / "a", binaries, script_exe=True, sign=False)
    r = run(tmp_path, "--prova", app)
    assert r.returncode == 2
    assert "non è un Mach-O" in r.stderr
    assert "unbound variable" not in r.stderr


# --- nested code that has entitlements of its own -----------------------------

HELPER = "Contents/Library/LoginItems/My Helper.app"


def app_with_a_recording_helper(tmp_path, binaries, ents) -> Path:
    (tmp_path / "a").mkdir()
    app = make_app(tmp_path / "a", binaries, helper=True, sign=False)
    helper = app / HELPER
    subprocess.run(["codesign", "--force", "--sign", "-", "--options", "runtime",
                    "--entitlements", str(ents), str(helper)], check=True, capture_output=True)
    subprocess.run(["codesign", "--force", "--sign", "-", "--options", "runtime",
                    "--entitlements", str(ents), str(app)], check=True, capture_output=True)
    assert AUDIO in entitlement_keys(helper)
    return app


def test_a_helper_with_entitlements_stops_the_run_instead_of_losing_them(tmp_path, binaries, ents):
    app = app_with_a_recording_helper(tmp_path, binaries, ents)
    r = run(tmp_path, "--prova", "--entitlements", ents, app)
    assert r.returncode == 4, r.stdout + r.stderr
    assert "My Helper" in r.stderr
    assert "--entitlements-annidato" in r.stderr
    assert "Prova superata" not in r.stdout


def test_a_helper_keeps_its_entitlements_when_the_run_is_told_which(tmp_path, binaries, ents):
    app = app_with_a_recording_helper(tmp_path, binaries, ents)
    r = run(tmp_path, "--prova", "--tieni", "--entitlements", ents,
            "--entitlements-annidato", f"{HELPER}={ents}", app)
    assert r.returncode == 0, r.stdout + r.stderr
    assert AUDIO in entitlement_keys(kept(r) / HELPER)


def test_a_helper_can_be_signed_without_entitlements_on_purpose(tmp_path, binaries, ents):
    app = app_with_a_recording_helper(tmp_path, binaries, ents)
    r = run(tmp_path, "--prova", "--tieni", "--entitlements", ents,
            "--entitlements-annidato", f"{HELPER}=-", app)
    assert r.returncode == 0, r.stdout + r.stderr
    assert AUDIO not in entitlement_keys(kept(r) / HELPER)


def test_the_entitlements_given_for_a_helper_are_checked_too(tmp_path, binaries, ents):
    app = app_with_a_recording_helper(tmp_path, binaries, ents)
    bad = entitlements_file(tmp_path / "bad.entitlements", "com.apple.security.get-task-allow")
    r = run(tmp_path, "--prova", "--entitlements", ents,
            "--entitlements-annidato", f"{HELPER}={bad}", app)
    assert r.returncode == 4
    assert "get-task-allow" in r.stderr


# --- bundles the script must not trip on --------------------------------------

def test_a_resource_bundle_without_info_plist_is_not_signed_on_its_own(tmp_path, binaries, ents):
    (tmp_path / "a").mkdir()
    app = make_app(tmp_path / "a", binaries, resources="bare")
    r = run(tmp_path, "--prova", "--entitlements", ents, app)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "sole risorse" in r.stdout


def test_a_resource_bundle_with_info_plist_passes(tmp_path, binaries, ents):
    (tmp_path / "a").mkdir()
    app = make_app(tmp_path / "a", binaries, resources="with-plist")
    r = run(tmp_path, "--prova", "--entitlements", ents, app)
    assert r.returncode == 0, r.stdout + r.stderr


def test_the_dry_run_prints_the_real_commands_with_the_real_path(tmp_path, binaries, ents):
    (tmp_path / "a").mkdir()
    app = make_app(tmp_path / "a", binaries)
    r = run(tmp_path, "--prova", "--entitlements", ents, "--profilo", "p", app)
    assert r.returncode == 0, r.stdout + r.stderr
    assert str(tmp_path / "a").replace(" ", "\\ ") in r.stdout
    assert "--output-format json" in r.stdout
    assert "notarytool log" in r.stdout


# --- what the documents say ----------------------------------------------------

def test_the_release_files_hold_no_personal_data():
    """The repository is public: no mail address, no certificate id, no work folder."""
    text = "\n".join(p.read_text() for p in (*RELEASE.glob("*.md"), *RELEASE.glob("*.sh")))
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text)
    assert not re.search(r"\(?\b[A-Z0-9]{10}\)", text.replace("TEAMID)", ""))
    assert "scriba-firma-prove" not in text
