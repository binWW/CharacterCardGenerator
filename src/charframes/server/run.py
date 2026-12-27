"""CLI launcher for the CharacterFrames LAN server with IP detection & terminal QR code."""

from __future__ import annotations

import argparse
import ipaddress
import os
import socket
import sys
from pathlib import Path

import psutil
import uvicorn

from charframes.config import get_app_paths
from charframes.core import setup_logging
from charframes.export import cleanup_stale_temp_dirs
from charframes.server.app import create_lan_app
from charframes.server.platform_fetcher import PlatformVideoFetcher
from charframes.server.task_manager import LanTaskManager

# Virtual / VPN / TUN adapter keywords to ignore when choosing a real physical LAN IP
_VIRTUAL_IFACE_KEYWORDS = (
    "meta",
    "mihomo",
    "clash",
    "sing-box",
    "wintun",
    "wireguard",
    "tailscale",
    "zerotier",
    "vethernet",
    "hyper-v",
    "wsl",
    "docker",
    "vmware",
    "virtualbox",
    "vbox",
    "vpn",
    "tun",
    "tap",
    "loopback",
)

_PHYSICAL_IFACE_HINTS = ("以太网", "ethernet", "wlan", "wi-fi", "wifi", "en0", "eth0")

# RFC 2544 benchmark range (198.18.0.0/15) commonly used by Clash/Mihomo TUN fake-IP
_BENCHMARK_NET = ipaddress.IPv4Network("198.18.0.0/15")


def list_lan_ipv4_candidates() -> list[tuple[str, str]]:
    """Return prioritized (iface_name, ipv4) pairs for physical LAN adapters only."""
    addrs_map = psutil.net_if_addrs()
    stats_map = psutil.net_if_stats()
    scored: list[tuple[tuple[int, int, int], str, str]] = []

    for iface_name, addrs in addrs_map.items():
        stat = stats_map.get(iface_name)
        if stat is not None and not stat.isup:
            continue

        lower_name = iface_name.lower()
        is_virtual = any(kw in lower_name for kw in _VIRTUAL_IFACE_KEYWORDS)
        if is_virtual:
            continue

        is_preferred_name = any(hint in lower_name for hint in _PHYSICAL_IFACE_HINTS)

        for addr in addrs:
            if addr.family != socket.AF_INET:
                continue
            try:
                ip_obj = ipaddress.IPv4Address(addr.address)
            except ValueError:
                continue

            if ip_obj.is_loopback or ip_obj.is_link_local or ip_obj in _BENCHMARK_NET:
                continue
            if not ip_obj.is_private:
                continue

            # Rank 192.168.x.x highest (home routers), then 10.x.x.x, then 172.16-31.x.x
            if ip_obj in ipaddress.IPv4Network("192.168.0.0/16"):
                subnet_rank = 0
            elif ip_obj in ipaddress.IPv4Network("10.0.0.0/8"):
                subnet_rank = 1
            else:
                subnet_rank = 2

            name_rank = 0 if is_preferred_name else 1
            speed_rank = -(stat.speed if stat and stat.speed else 0)
            scored.append(((subnet_rank, name_rank, speed_rank), iface_name, str(ip_obj)))

    scored.sort(key=lambda item: item[0])
    return [(iface, ip) for _, iface, ip in scored]


def detect_lan_ipv4() -> str:
    """Detect the best physical LAN IPv4 address (skipping Clash/VPN TUN & virtual adapters)."""
    candidates = list_lan_ipv4_candidates()
    if candidates:
        return candidates[0][1]

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 80))
            ip = sock.getsockname()[0]
            ip_obj = ipaddress.IPv4Address(ip)
            if not ip_obj.is_loopback and ip_obj not in _BENCHMARK_NET:
                return ip
    except Exception:
        pass
    return "127.0.0.1"


def _print_qr_banner(
    lan_url: str,
    local_url: str,
    candidates: list[tuple[str, str]],
    port: int,
) -> None:
    print("=" * 68)
    print(" CharacterFrames 局域网移动服务已启动（免密局域网访问）")
    print("=" * 68)
    print(f" 推荐手机访问地址：{lan_url}")
    if len(candidates) > 1:
        print(" 其他可用局域网网卡地址：")
        for iface, ip in candidates[1:]:
            print(f"   - [{iface}] http://{ip}:{port}")
    print(f" 本机浏览器访问地址：{local_url}")
    print(" 提示：手机与电脑需在同一局域网；若仍超时，请确认 Windows 防火墙已放行 TCP "
          f"{port} 端口。")
    print("-" * 68)
    try:
        import segno  # type: ignore[import-untyped]

        qr = segno.make(lan_url)
        qr.terminal(compact=True)
    except Exception:
        pass
    print("-" * 68)


def parse_server_args(argv: list[str] | None = None) -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        prog="charframes-lan",
        description="启动 CharacterFrames 本地局域网 Web 服务（手机扫码下载抖音/小红书并分析）",
    )
    parser.add_argument("--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0）")
    parser.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    parser.add_argument(
        "--workspace-dir",
        type=Path,
        default=project_root / "lan_workspace",
        help="局域网任务工作目录（默认 <项目目录>/lan_workspace）",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=project_root,
        help="项目根目录（用于定位 downloads/ 下的 DouK-Downloader 与 XHS-Downloader）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = parse_server_args(argv)
    paths = get_app_paths()
    os.environ.setdefault("MPLCONFIGDIR", str(paths.temp_root_dir / "matplotlib"))
    setup_logging(paths.logs_dir)
    cleanup_stale_temp_dirs(paths.temp_root_dir)

    fetcher = PlatformVideoFetcher(project_root=args.project_root)
    manager = LanTaskManager(
        workspace_dir=args.workspace_dir,
        paths=paths,
        fetcher=fetcher,
    )
    app = create_lan_app(manager)

    candidates = list_lan_ipv4_candidates()
    lan_ip = candidates[0][1] if candidates else detect_lan_ipv4()
    lan_url = f"http://{lan_ip}:{args.port}"
    local_url = f"http://127.0.0.1:{args.port}"
    _print_qr_banner(lan_url, local_url, candidates, args.port)

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        manager.shutdown()


if __name__ == "__main__":
    main()
