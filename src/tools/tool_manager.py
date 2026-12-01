"""
Tool Manager Module

Responsibility: Managing safe, read-only local PC and environment inspection tools.
All operations are safe, controlled, and strictly offline.
"""

from typing import Dict, Callable
import logging

from src.tools.environment import EnvironmentTools
from src.tools.system import SystemTools

logger = logging.getLogger("nomad.ToolManager")


class ToolManager:
    """Manages safe, read-only local PC and environment awareness tools."""

    def __init__(self, config=None):
        self._config = config
        self._tools: Dict[str, Callable[[], str]] = {
            "get_current_time": EnvironmentTools.get_current_time,
            "get_current_date": EnvironmentTools.get_current_date,
            "get_system_info": EnvironmentTools.get_system_info,
            "get_cpu_usage": SystemTools.get_cpu_info,
            "get_memory_usage": SystemTools.get_ram_info,
            "get_disk_usage": SystemTools.get_disk_info,
            "get_battery_status": SystemTools.get_battery_status,
            "get_network_status": SystemTools.get_network_status,
            "get_python_version": SystemTools.get_python_version,
            "get_os_info": SystemTools.get_os_info,
        }

    def execute(self, tool_name: str) -> str:
        """
        Execute a registered tool safely.
        Returns the output string, or a clear fallback message if tool fails or is unknown.
        """
        if tool_name not in self._tools:
            logger.warning(f"Attempted to execute unregistered tool: {tool_name}")
            return "Nomad doesn't have access to that right now."

        try:
            result = self._tools[tool_name]()
            return result
        except Exception as e:
            logger.error(f"Error executing tool '{tool_name}': {e}")
            return "Nomad doesn't have access to that right now."

    def get_tool_names(self):
        return list(self._tools.keys())
