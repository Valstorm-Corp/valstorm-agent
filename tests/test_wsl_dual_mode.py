"""Tests for Option A dual-mode Windows + WSL capability detection and shell routing."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core import sandbox as sb


def test_get_wsl_distros_filters_docker_desktop_and_detects_capabilities():
    utf16_output = "Ubuntu\r\ndocker-desktop\r\ndocker-desktop-data\r\nDebian\r\n".encode("utf-16-le")
    fake_res = SimpleNamespace(returncode=0, stdout=utf16_output)

    with patch.object(sb.subprocess, "run", return_value=fake_res):
        distros = sb.get_wsl_distros(platform_override="win32", force_refresh=True)
        assert distros == ["Ubuntu", "Debian"]

        caps = sb.detect_host_capabilities(platform_override="win32")
        assert caps == ["windows", "wsl", "code"]

    # Windows without WSL installed
    empty_res = SimpleNamespace(returncode=1, stdout=b"")
    with patch.object(sb.subprocess, "run", return_value=empty_res):
        assert sb.get_wsl_distros(platform_override="win32", force_refresh=True) == []
        assert sb.detect_host_capabilities(platform_override="win32") == ["windows", "code"]

    # macOS & Linux
    assert sb.detect_host_capabilities(platform_override="darwin") == ["macos", "code"]
    assert sb.detect_host_capabilities(platform_override="linux") == ["linux", "code"]


def test_is_wsl_path_recognizes_unc_and_posix_paths():
    assert sb.is_wsl_path(r"\\wsl.localhost\Ubuntu\home\aubrie\repo") is True
    assert sb.is_wsl_path(r"\\wsl$\Ubuntu\var\www") is True
    assert sb.is_wsl_path("/home/aubrie/monorepo") is True
    assert sb.is_wsl_path("/workspace/monorepo") is True
    assert sb.is_wsl_path(r"C:\Users\aubrie\Documents") is False
    assert sb.is_wsl_path(None) is False


@pytest.mark.asyncio
async def test_host_sandbox_auto_routes_to_wsl_on_windows_for_wsl_path_or_explicit_shell(tmp_path):
    fake_proc = MagicMock()
    fake_proc.returncode = 0
    fake_proc.communicate = AsyncMock(return_value=(b"ok\n__VSAGENT_CWD__/home/aubrie/repo\n", b""))

    host = sb.HostSandbox(base_dir=str(tmp_path))

    with (
        patch.object(sb.sys, "platform", "win32"),
        patch.object(sb, "get_default_wsl_distro", return_value="Ubuntu"),
        patch.object(sb.asyncio, "create_subprocess_exec", new=AsyncMock(return_value=fake_proc)) as mock_exec,
    ):
        # 1. Explicit shell="wsl"
        out1 = await host.exec_command("pwd", workdir=r"C:\Users\aubrie\repo", shell="wsl")
        assert "ok" in out1
        args1 = mock_exec.call_args.args
        assert args1[0] == "wsl.exe"
        assert args1[1:4] == ("-d", "Ubuntu", "--cd")
        assert args1[4] == "/mnt/c/Users/aubrie/repo"

        # 2. shell="auto" with a WSL path automatically dispatches to wsl.exe
        mock_exec.reset_mock()
        out2 = await host.exec_command("ls", workdir="/home/aubrie/repo", shell="auto")
        assert "ok" in out2
        args2 = mock_exec.call_args.args
        assert args2[0] == "wsl.exe"
        assert args2[4] == "/home/aubrie/repo"
