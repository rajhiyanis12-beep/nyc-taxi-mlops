"""Move the production alias back to an earlier version, then tell the service to reload.
Usage: python -m taxi.rollback [VERSION]      default: the version just before the current one
       python -m taxi.rollback --reload-only  do not move the alias, only make the service load it
"""
import os
import sys

import httpx
import mlflow

from taxi import config


def reload_service() -> dict | None:
    """Ask the running API to pick up the alias. Returns None when the API is not reachable."""
    url = os.getenv("API_URL", "http://localhost:8000")
    headers = {"X-Admin-Token": os.environ["ADMIN_TOKEN"]} if os.getenv("ADMIN_TOKEN") else {}
    try:
        r = httpx.post(f"{url}/reload", headers=headers, timeout=60)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError as e:
        print(f"service not reloaded ({e}): restart it or call POST /reload")
        return None


def rollback(target: str | None = None) -> tuple[str, str]:
    client = mlflow.MlflowClient()
    name, alias = config.model_name(), config.model_alias()
    current = int(client.get_model_version_by_alias(name, alias).version)
    if target is None:
        earlier = [int(v.version) for v in client.search_model_versions(f"name='{name}'") if int(v.version) < current]
        if not earlier:
            raise SystemExit(f"{name} v{current} is the first version: nothing to roll back to")
        target = str(max(earlier))
    client.get_model_version(name, target)  # fails loudly if the version does not exist
    client.set_registered_model_alias(name, alias, target)
    return str(current), str(target)


if __name__ == "__main__":
    mlflow.set_tracking_uri(config.tracking_uri())
    if "--reload-only" in sys.argv:
        print(f"service: {reload_service()}")
        sys.exit(0)
    before, after = rollback(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"{config.model_name()}@{config.model_alias()}: v{before} -> v{after}")
    print(f"service: {reload_service()}")
