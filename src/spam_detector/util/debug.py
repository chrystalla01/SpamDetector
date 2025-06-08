import os
import sys
from loguru import logger
from spam_detector.common.abstract_singleton import AbstractSingleton
from spam_detector.util.paths import PathUtil


class Log(AbstractSingleton):
    
    def _init_hook(self) -> None:  
        # Build path to log directory
        self._current_dir = os.path.dirname(os.path.abspath(__file__))
        self._log_dir = os.path.join(PathUtil().get_data_path(), 'logs')
        self._log_dir = os.path.normpath(self._log_dir)
        os.makedirs(self._log_dir, exist_ok=True)
        
        # Remove default logger (since we're adding a console logger and file logger)
        self._logger = logger
        self._logger.remove()
        # Add timer level
        self._logger.level("TIMER", no=10, color="<cyan>", icon="[TIMER]")
        self._logger.add(
            os.path.join(self._log_dir, "app_{time:YYYY-MM-DD}.log"),
            rotation=("1 day"),  # Rotate logs daily
            level=0,  # Lowest log level
            format="{time:YYYY-MM-DD HH:mm:ss} ({level}) | {message}",
            enqueue=True  # Ensures logs are queued
        )
        # Console logger
        self._logger.add(
            sys.stdout,
            level=0,  # Lowest log level
            enqueue=True,
            format="<yellow>{time:YYYY-MM-DD HH:mm:ss}</yellow> ({level}) | <white>{message}</white>"
        )
        # Finished setup
        self._logger.info("------------------- Session Start -------------------")
        
            
    @classmethod
    def trace(cls, message : str, source = None) -> None:
        """Trace log. Levels:
        *TRACE
        DEBUG
        INFO
        SUCCESS
        WARNING
        ERROR
        CRITICAL

        Args:
            message (str): message to log
            source (str, optional): Source object of the message. Defaults to None.
        """
        if source == None:
            Log()._logger.trace(f"{message}")
        else:
            Log()._logger.trace(f"({source.__class__.__name__}) | {message}")
        
        
    @classmethod
    def debug(cls, message : str, source = None) -> None:
        """Debug log. Levels:
        TRACE
        *DEBUG
        INFO
        SUCCESS
        WARNING
        ERROR
        CRITICAL

        Args:
            message (str): message to log
            source (str, optional): Source object of the message. Defaults to None.
        """
        if source == None:
            Log()._logger.debug(f"{message}")
        else:
            Log()._logger.debug(f"({source.__class__.__name__}) | {message}")
    
    @classmethod
    def info(cls, message : str, source = None) -> None:
        """Info log. Levels:
        TRACE
        DEBUG
        *INFO
        SUCCESS
        WARNING
        ERROR
        CRITICAL

        Args:
            message (str): message to log
            source (str, optional): Source object of the message. Defaults to None.
        """
        if source == None:
            Log()._logger.info(f"{message}")
        else:
            Log()._logger.info(f"({source.__class__.__name__}) | {message}")
        
    @classmethod
    def success(cls, message : str, source = None) -> None:
        """Success log. Levels:
        TRACE
        DEBUG
        INFO
        *SUCCESS
        WARNING
        ERROR
        CRITICAL

        Args:
            message (str): message to log
            source (str, optional): Source object of the message. Defaults to None.
        """
        if source == None:
            Log()._logger.success(f"{message}")
        else:
            Log()._logger.success(f"({source.__class__.__name__}) | {message}")
        
    @classmethod
    def warning(cls, message : str, source = None) -> None:
        """Warning log. Levels:
        TRACE
        DEBUG
        INFO
        SUCCESS
        *WARNING
        ERROR
        CRITICAL

        Args:
            message (str): message to log
            source (str, optional): Source object of the message. Defaults to None.
        """
        if source == None:
            Log()._logger.warning(f"{message}")
        else:
            Log()._logger.warning(f"({source.__class__.__name__}) | {message}")
    
    @classmethod
    def error(cls, message : str, source = None) -> None:
        """Error log. Levels:
        TRACE
        DEBUG
        INFO
        SUCCESS
        WARNING
        *ERROR
        CRITICAL

        Args:
            message (str): message to log
            source (str, optional): Source object of the message. Defaults to None.
        """
        if source == None:
            Log()._logger.error(f"{message}")
        else:
            Log()._logger.error(f"({source.__class__.__name__}) | {message}")
        
    @classmethod
    def critical(cls, message : str, source = None) -> None:
        """Critical log. Levels:
        TRACE
        DEBUG
        INFO
        SUCCESS
        WARNING
        ERROR
        *CRITICAL

        Args:
            message (str): message to log
            source (str, optional): Source object of the message. Defaults to None.
        """
        if source == None:
            Log()._logger.critical(f"{message}")
        else:
            Log()._logger.critical(f"({source.__class__.__name__}) | {message}")
            
    @classmethod
    def _timer(cls, message : str) -> None:
        """Should not be called outside of Timer class
        """
        Log()._logger.log("TIMER", message)
        
        
import time
    
class Timer():
    """Timer utility that starts and stops a timer and logs elapsed time
    """
    def __init__(self) -> None:
        self.start_time = 0.0
        self.timer_running = False
        self.process = ""
    
    def start(self, process : str) -> None:
        self.process = process
        
        if(not self.timer_running):
            self.start_time = time.time()
            self.timer_running = True
        else:
            Log()._timer(f"Tried starting timer while one already running for [{self.process}]")

    def stop(self) -> None:
        """End timer and calculate the time since the last call start of the timer"""
        if(self.timer_running):
            global start_time
            end_time = time.time()
            elapsed_time = end_time - self.start_time
            self.timer_running = False
            Log()._timer(f"Process [{self.process}] took: {elapsed_time:.2f} seconds")
        else:
            Log()._timer("Tried stopping timer when no timer running")
    