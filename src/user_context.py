from dataclasses import dataclass

@dataclass(frozen=True)
class UserContext:
    """Values the app passes on every call. Set by the application, never by the model."""
    user_id: str
