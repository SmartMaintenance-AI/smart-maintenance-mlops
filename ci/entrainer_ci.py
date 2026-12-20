import os
import sys
import time
import tempfile
import subprocess
import urllib.request

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

TRACKING_URI = "http://127.0.0.1:5000"

# Adapter aux noms des scripts des J2, J4 et J5
MODULES = [
    "data.prepare_data",
    "data.split_data",
    "training.train_mlflow",
    "registry.register_model",
    "ci.assign_champion",
    "registry.exporter_modele",
]


def run_module(module, env):

    print(f"\nExecution : {module}", flush=True)

    subprocess.run(
        [sys.executable, "-m", module],
        cwd=ROOT,
        env=env,
        check=True
    )


def wait_for_mlflow(server):

    for _ in range(120):

        if server.poll() is not None:
            raise RuntimeError("MLflow s'est arrete")

        try:

            with urllib.request.urlopen(
                f"{TRACKING_URI}/health",
                timeout=3
            ) as response:

                if response.status == 200:
                    print("MLflow disponible")
                    return

        except Exception:
            time.sleep(2)

    raise RuntimeError("MLflow ne repond pas")


def main():

    env = os.environ.copy()
    env["MLFLOW_TRACKING_URI"] = TRACKING_URI

    with tempfile.TemporaryDirectory() as directory:

        workspace = Path(directory)

        database = workspace / "mlflow.db"
        artifacts = workspace / "artifacts"

        server = subprocess.Popen(
            [
                "mlflow",
                "server",
                "--backend-store-uri",
                f"sqlite:///{database.as_posix()}",
                "--serve-artifacts",
                "--artifacts-destination",
                str(artifacts),
                "--host",
                "127.0.0.1",
                "--port",
                "5000",
                "--workers",
                "1"
            ],
            cwd=ROOT,
            env=env
        )

        try:

            wait_for_mlflow(server)

            for module in MODULES:
                run_module(module, env)

            print("\nEntrainement CI termine avec succes")

        finally:

            server.terminate()

            try:
                server.wait(timeout=15)

            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()