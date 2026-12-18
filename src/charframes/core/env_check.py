"""Runtime environment checks for Stage 0 and startup diagnostics."""

from __future__ import annotations

import importlib
import platform
import shutil
import sys
from dataclasses import dataclass, field
from enum import Enum

from charframes.config.paths import AppPaths


class CheckStatus(str, Enum):
    OK = "ok"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class CheckItem:
    name: str
    status: CheckStatus
    summary: str
    detail: str = ""


@dataclass
class EnvironmentReport:
    items: list[CheckItem] = field(default_factory=list)
    cuda_available: bool = False
    gpu_name: str | None = None
    gpu_vram_gb: float | None = None

    @property
    def is_ready_for_analysis(self) -> bool:
        return self.cuda_available and all(
            item.status != CheckStatus.ERROR for item in self.items
        )


def _check_python() -> CheckItem:
    ver = sys.version_info
    version_str = f"{ver.major}.{ver.minor}.{ver.micro}"
    ok = ver >= (3, 11)
    return CheckItem(
        name="Python 运行时",
        status=CheckStatus.OK if ok else CheckStatus.ERROR,
        summary=f"Python {version_str} ({platform.machine()})",
        detail=sys.executable,
    )


def _check_torch_cuda() -> tuple[CheckItem, bool, str | None, float | None]:
    try:
        import torch  # type: ignore[import-untyped]
    except Exception as exc:
        return (
            CheckItem(
                name="PyTorch 与 CUDA GPU",
                status=CheckStatus.ERROR,
                summary="未安装 PyTorch",
                detail=str(exc),
            ),
            False,
            None,
            None,
        )

    torch_ver = getattr(torch, "__version__", "unknown")
    cuda_ver = getattr(torch.version, "cuda", None)
    if not torch.cuda.is_available():
        return (
            CheckItem(
                name="PyTorch 与 CUDA GPU",
                status=CheckStatus.ERROR,
                summary=f"CUDA 不可用 (PyTorch {torch_ver})",
                detail="当前版本要求支持 CUDA 的 NVIDIA 独立显卡，不进入慢速 CPU 回退。",
            ),
            False,
            None,
            None,
        )

    device_idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device_idx)
    gpu_name = props.name
    vram_gb = round(props.total_memory / (1024**3), 2)

    # Quick GPU tensor smoke test to confirm kernels execute on this GPU architecture.
    try:
        x = torch.ones((64, 64), device="cuda")
        y = (x @ x).sum().item()
        if abs(y - 64 * 64 * 64) > 1e-2:
            raise RuntimeError(f"CUDA 冒烟计算结果异常: {y}")
    except Exception as exc:
        return (
            CheckItem(
                name="PyTorch 与 CUDA GPU",
                status=CheckStatus.ERROR,
                summary=f"检测到 {gpu_name}，但 CUDA 内核执行失败",
                detail=str(exc),
            ),
            False,
            gpu_name,
            vram_gb,
        )

    status = CheckStatus.OK if vram_gb >= 6.0 else CheckStatus.WARNING
    detail = f"PyTorch {torch_ver} | CUDA {cuda_ver} | 显存 {vram_gb:.2f} GB"
    if vram_gb < 6.0:
        detail += "（建议 8 GB 显存以保证处理速度）"

    return (
        CheckItem(
            name="PyTorch 与 CUDA GPU",
            status=status,
            summary=f"{gpu_name} ({vram_gb:.1f} GB VRAM)",
            detail=detail,
        ),
        True,
        gpu_name,
        vram_gb,
    )


def _check_optional_module(display_name: str, module_name: str, required: bool = True) -> CheckItem:
    try:
        mod = importlib.import_module(module_name)
        ver = getattr(mod, "__version__", "已安装")
        return CheckItem(
            name=display_name,
            status=CheckStatus.OK,
            summary=f"{module_name} {ver}",
            detail="模块可正常导入",
        )
    except Exception as exc:
        return CheckItem(
            name=display_name,
            status=CheckStatus.ERROR if required else CheckStatus.WARNING,
            summary=f"未就绪 ({module_name})",
            detail=str(exc),
        )


def _check_ffmpeg() -> CheckItem:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return CheckItem(
            name="FFmpeg 可执行程序",
            status=CheckStatus.OK,
            summary="已检测到系统 FFmpeg",
            detail=ffmpeg_path,
        )
    # PyAV bundles FFmpeg libraries, so missing CLI ffmpeg is only a warning if av is installed.
    try:
        import av  # type: ignore[import-untyped]

        return CheckItem(
            name="FFmpeg / PyAV",
            status=CheckStatus.OK,
            summary=f"使用 PyAV 内置 FFmpeg ({getattr(av, '__version__', 'installed')})",
            detail="系统 PATH 未检测到独立 ffmpeg.exe，PyAV 自带解码库可满足抽帧与重解码。",
        )
    except Exception:
        return CheckItem(
            name="FFmpeg / PyAV",
            status=CheckStatus.WARNING,
            summary="未检测到 PyAV 或系统 FFmpeg",
            detail="阶段 1 需安装 PyAV (av) 或随应用分发 FFmpeg。",
        )


def _check_directories(paths: AppPaths) -> CheckItem:
    try:
        paths.ensure_dirs()
        test_file = paths.temp_root_dir / ".write_check"
        test_file.write_text("ok", encoding="utf-8")
        test_file.unlink(missing_ok=True)
        return CheckItem(
            name="本地数据目录",
            status=CheckStatus.OK,
            summary="配置、模型、日志与临时目录可读写",
            detail=f"根目录: {paths.base_dir}",
        )
    except Exception as exc:
        return CheckItem(
            name="本地数据目录",
            status=CheckStatus.ERROR,
            summary="本地目录不可写",
            detail=f"{paths.base_dir} ({exc})",
        )


def run_environment_checks(paths: AppPaths) -> EnvironmentReport:
    """Run all local environment diagnostics without making any network requests."""
    report = EnvironmentReport()
    report.items.append(_check_python())

    cuda_item, cuda_ok, gpu_name, vram_gb = _check_torch_cuda()
    report.items.append(cuda_item)
    report.cuda_available = cuda_ok
    report.gpu_name = gpu_name
    report.gpu_vram_gb = vram_gb

    report.items.append(_check_optional_module("桌面界面 (Flet)", "flet", required=True))
    report.items.append(_check_ffmpeg())
    report.items.append(
        _check_optional_module("图像处理 (OpenCV)", "cv2", required=False)
    )
    report.items.append(
        _check_optional_module("人体姿态 (Ultralytics)", "ultralytics", required=False)
    )
    report.items.append(
        _check_optional_module("人脸关键点 (MediaPipe)", "mediapipe", required=False)
    )
    report.items.append(_check_directories(paths))
    return report
