"""Secrets from AWS SSM Parameter Store, for the Lambda deployment.

When SSM_PARAMETER_PATH is set (e.g. "/housingmind/prod/"), every parameter directly under
that path is read once at startup, decrypted, and put into the environment under its last
name segment ("/housingmind/prod/GROQ_API_KEY" -> GROQ_API_KEY). Settings then read them
like any other environment variable, so the rest of the app does not know about AWS.

Variables that are already set win, so a local .env or an explicit override still works.
Without SSM_PARAMETER_PATH nothing happens and boto3 is never imported.
"""

from __future__ import annotations

import os
from collections.abc import MutableMapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mypy_boto3_ssm import SSMClient

SSM_PATH_ENV = "SSM_PARAMETER_PATH"


def fetch_parameters(path: str, client: SSMClient | None = None) -> dict[str, str]:
    """All parameters directly under `path`, decrypted, keyed by their upper-cased last segment."""
    if client is None:
        import boto3  # only needed on AWS; region and credentials come from the Lambda runtime

        client = boto3.client("ssm")
    values: dict[str, str] = {}
    paginator = client.get_paginator("get_parameters_by_path")
    for page in paginator.paginate(Path=path, WithDecryption=True, Recursive=False):
        for parameter in page.get("Parameters", []):
            name, value = parameter.get("Name"), parameter.get("Value")
            if name and value is not None:
                values[name.rsplit("/", 1)[-1].upper()] = value
    return values


def load_ssm_into_environ(
    environ: MutableMapping[str, str] | None = None,
    client: SSMClient | None = None,
) -> list[str]:
    """Fill missing environment variables from SSM. Returns the names it set (never values)."""
    env = os.environ if environ is None else environ
    path = env.get(SSM_PATH_ENV, "").strip()
    if not path:
        return []
    if not path.endswith("/"):
        path += "/"
    loaded = []
    for name, value in fetch_parameters(path, client).items():
        if name not in env:
            env[name] = value
            loaded.append(name)
    return sorted(loaded)
