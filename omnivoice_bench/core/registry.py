"""Global registry for models, tasks, and metrics."""

_REGISTRIES = {}


class Registry:
    """Simple registry pattern for dynamic component lookup."""

    def __init__(self, name: str):
        self.name = name
        self._entries = {}
        _REGISTRIES[name] = self

    def register(self, name: str = None):
        """Decorator to register a class or function."""
        def decorator(cls):
            key = name or cls.__name__
            if key in self._entries:
                raise ValueError(f"{key} already registered in {self.name}")
            self._entries[key] = cls
            return cls
        return decorator

    def get(self, name: str):
        if name not in self._entries:
            avail = list(self._entries.keys())
            raise KeyError(f"{name} not in {self.name} registry. Available: {avail}")
        return self._entries[name]

    def list_entries(self):
        return list(self._entries.keys())

    def __contains__(self, name):
        return name in self._entries

    def __len__(self):
        return len(self._entries)


MODEL_REGISTRY = Registry("models")
TASK_REGISTRY = Registry("tasks")
METRIC_REGISTRY = Registry("metrics")
