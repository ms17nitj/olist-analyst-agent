import mlflow
from config import settings

def setup_mlflow_tracking(experiment_name: str) -> str:
    """Configure local SQLite tracking, artifact root, and active experiment."""
    settings.mlflow_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = settings.mlflow_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    db_path = settings.mlflow_dir / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{db_path.resolve()}")

    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(
            name=experiment_name,
            artifact_location=artifacts_dir.resolve().as_uri(),
            )

    mlflow.set_experiment(experiment_name)
    return mlflow.get_tracking_uri()
