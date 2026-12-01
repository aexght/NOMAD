import datetime
import platform
import psutil

class EnvironmentTools:
    @staticmethod
    def get_current_time() -> str:
        return datetime.datetime.now().strftime("%I:%M %p")

    @staticmethod
    def get_current_date() -> str:
        return datetime.datetime.now().strftime("%A, %B %d, %Y")

    @staticmethod
    def get_system_info() -> str:
        return f"OS: {platform.system()} {platform.release()}, Python: {platform.python_version()}"

    @staticmethod
    def get_cpu_usage() -> str:
        return f"{psutil.cpu_percent(interval=0.1)}%"

    @staticmethod
    def get_memory_usage() -> str:
        mem = psutil.virtual_memory()
        return f"Available: {mem.available / (1024**3):.1f} GB, Used: {mem.percent}%"

    @staticmethod
    def get_disk_usage() -> str:
        root = "C:\\" if platform.system() == "Windows" else "/"
        disk = psutil.disk_usage(root)
        return f"Free: {disk.free / (1024**3):.1f} GB, Used: {disk.percent}%"
