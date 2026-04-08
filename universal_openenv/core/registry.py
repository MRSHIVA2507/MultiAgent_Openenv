"""
registry.py — Plugin-based task registry with auto-discovery for Universal OpenEnv.

TaskRegistry scans the envs/ directory at startup, imports every *_env.py
module, finds all classes that subclass BaseEnv, and registers them by their
ENV_NAME class attribute. No environment name is hardcoded here.

Adding a new domain: drop one *_env.py file in envs/. Restart the server.
Done. Zero changes to registry.py, server.py, or inference.py.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import logging
import pkgutil
from pathlib import Path
from typing import Dict, List, Optional, Type

from universal_openenv.core.base_env import BaseEnv, TaskSpec

logger = logging.getLogger(__name__)


class TaskRegistry:
    """
    Auto-discovering registry for all BaseEnv subclasses.

    On construction, TaskRegistry scans the universal_openenv/envs/ package,
    imports every module, inspects each for BaseEnv subclasses, and registers
    them by ENV_NAME. Import errors are caught and logged as warnings — a
    broken environment file never prevents the server from starting.

    Usage::

        registry = TaskRegistry()
        env = registry.get_env("email")
        tasks = registry.list_tasks("email")
        manifest = registry.get_manifest()
    """

    def __init__(self) -> None:
        """
        Initialise the registry and trigger auto-discovery of all envs.

        Scans universal_openenv.envs for importable modules and registers
        all BaseEnv subclasses found.
        """
        # Maps ENV_NAME -> BaseEnv subclass (not instance — instantiated per request)
        self._env_classes: Dict[str, Type[BaseEnv]] = {}
        self._discover_environments()

    def _discover_environments(self) -> None:
        """
        Scan universal_openenv.envs for BaseEnv subclass definitions.

        For each importable module in the envs package:
          1. Import it via importlib.
          2. Inspect all class objects in the module.
          3. Register any concrete (non-abstract) BaseEnv subclass by ENV_NAME.

        Import errors are caught and logged — they never raise.
        """
        try:
            import universal_openenv.envs as envs_pkg
        except ImportError as exc:
            logger.error("Cannot import universal_openenv.envs package: %s", exc)
            return

        envs_package_path = Path(inspect.getfile(envs_pkg)).parent

        for module_info in pkgutil.iter_modules([str(envs_package_path)]):
            module_name = f"universal_openenv.envs.{module_info.name}"
            try:
                module = importlib.import_module(module_name)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Skipping %s — import failed: %s", module_name, exc
                )
                continue

            for _attr_name, obj in inspect.getmembers(module, inspect.isclass):
                if (
                    issubclass(obj, BaseEnv)
                    and obj is not BaseEnv
                    and not inspect.isabstract(obj)
                    and obj.ENV_NAME  # must have a non-empty ENV_NAME
                ):
                    if obj.ENV_NAME in self._env_classes:
                        logger.warning(
                            "ENV_NAME '%s' already registered — skipping duplicate in %s",
                            obj.ENV_NAME,
                            module_name,
                        )
                        continue
                    self._env_classes[obj.ENV_NAME] = obj
                    logger.info(
                        "Registered environment: %s (from %s)",
                        obj.ENV_NAME,
                        module_name,
                    )

        logger.info(
            "TaskRegistry ready. Registered envs: %s",
            list(self._env_classes.keys()),
        )

    def get_env(self, name: str) -> BaseEnv:
        """
        Instantiate and return a fresh BaseEnv for the given environment name.

        A new instance is created on each call to prevent state bleed between
        parallel evaluation requests. The instance is not cached.

        Args:
            name: The ENV_NAME to retrieve (e.g. "email", "sql").

        Returns:
            A new, state-clean BaseEnv instance for the requested environment.

        Raises:
            KeyError: If the environment name is not registered.
        """
        if name not in self._env_classes:
            raise KeyError(
                f"Environment '{name}' not found. "
                f"Registered: {list(self._env_classes.keys())}"
            )
        return self._env_classes[name]()

    def list_envs(self) -> List[str]:
        """
        Return a sorted list of all registered ENV_NAME strings.

        Returns:
            Sorted list of environment name strings.
        """
        return sorted(self._env_classes.keys())

    def list_tasks(self, env_name: str) -> List[TaskSpec]:
        """
        Return all TaskSpec objects for the specified environment.

        The list is always ordered easy → medium → hard.

        Args:
            env_name: The ENV_NAME of the environment.

        Returns:
            List of TaskSpec instances.

        Raises:
            KeyError: If the environment is not registered.
        """
        env_instance = self.get_env(env_name)
        return env_instance.tasks

    def get_manifest(self) -> dict:
        """
        Build the full registry manifest returned by GET /envs.

        The manifest lists all environments and their tasks, including
        all TaskSpec fields. This is the data source inference.py reads
        at runtime for dynamic task discovery.

        Returns:
            Dict with key "environments" containing a list of env dicts,
            each with name, display_name, description, and tasks list.
        """
        environments = []
        for env_name in self.list_envs():
            env_class = self._env_classes[env_name]
            try:
                env_instance = env_class()
                task_dicts = [task.model_dump() for task in env_instance.tasks]
                environments.append(
                    {
                        "name": env_name,
                        "display_name": env_class.ENV_DISPLAY_NAME,
                        "description": env_class.ENV_DESCRIPTION,
                        "tasks": task_dicts,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Could not build manifest for '%s': %s", env_name, exc
                )

        return {"environments": environments}

    def is_registered(self, env_name: str) -> bool:
        """
        Check whether an environment name is currently registered.

        Args:
            env_name: The ENV_NAME to check.

        Returns:
            True if registered, False otherwise.
        """
        return env_name in self._env_classes

    def is_valid_task(self, env_name: str, task_id: str) -> bool:
        """
        Check whether a task_id is valid for the given environment.

        Args:
            env_name: The ENV_NAME to check.
            task_id: The task identifier to validate.

        Returns:
            True if the task exists in the environment, False otherwise.
        """
        if not self.is_registered(env_name):
            return False
        return any(t.id == task_id for t in self.list_tasks(env_name))
