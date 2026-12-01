"""
System and PC Awareness Tools

Responsibility: Safe, read-only inspection of the local PC environment.
Strictly offline: no network calls, no subprocess command execution, no registry changes.
"""

import sys
import platform
import psutil
from typing import Dict, Any, Optional

class SystemTools:
    """Read-only system awareness inspection tools."""

    @staticmethod
    def get_os_info() -> str:
        """Returns operating system release, build, and architecture."""
        return f"{platform.system()} {platform.release()} ({platform.machine()})"

    @staticmethod
    def get_python_version() -> str:
        """Returns Python interpreter version."""
        return f"Python {platform.python_version()}"

    @staticmethod
    def get_cpu_info() -> str:
        """Returns CPU usage percentage and core counts."""
        try:
            percent = psutil.cpu_percent(interval=0.1)
            logical = psutil.cpu_count(logical=True)
            physical = psutil.cpu_count(logical=False)
            return f"CPU usage is {percent}% across {physical} physical ({logical} logical) cores."
        except Exception as e:
            return f"CPU info unavailable: {e}"

    @staticmethod
    def get_ram_info() -> str:
        """Returns total, used, and available RAM."""
        try:
            mem = psutil.virtual_memory()
            total_gb = mem.total / (1024**3)
            avail_gb = mem.available / (1024**3)
            used_gb = mem.used / (1024**3)
            return f"{used_gb:.1f} GB used out of {total_gb:.1f} GB total ({mem.percent}% used, {avail_gb:.1f} GB available)."
        except Exception as e:
            return f"RAM info unavailable: {e}"

    @staticmethod
    def get_disk_info() -> str:
        """Returns primary disk usage statistics."""
        try:
            # Check C: on Windows, or / on other systems
            root = "C:\\" if platform.system() == "Windows" else "/"
            disk = psutil.disk_usage(root)
            free_gb = disk.free / (1024**3)
            total_gb = disk.total / (1024**3)
            return f"Disk ({root}): {free_gb:.1f} GB free out of {total_gb:.1f} GB ({disk.percent}% used)."
        except Exception as e:
            return f"Disk info unavailable: {e}"

    @staticmethod
    def get_battery_status() -> str:
        """Returns battery charge percentage and power plugged state."""
        try:
            battery = psutil.sensors_battery()
            if battery is None:
                return "No battery detected (system is running on direct AC power)."
            plugged_str = "plugged in" if battery.power_plugged else "discharging"
            return f"Battery is at {battery.percent}% ({plugged_str})."
        except Exception as e:
            return f"Battery status unavailable: {e}"

    @staticmethod
    def get_network_status() -> str:
        """
        Returns local network interface status without external network calls.
        Only inspects local adapter link states.
        """
        try:
            stats = psutil.net_if_stats()
            active_interfaces = []
            for iface, stat in stats.items():
                if stat.isup and not iface.lower().startswith("loopback"):
                    active_interfaces.append(iface)
            if active_interfaces:
                ifaces = ", ".join(active_interfaces[:3])
                return f"Local network interfaces are up ({ifaces})."
            return "No active local network interfaces detected."
        except Exception as e:
            return f"Local network status unavailable: {e}"
