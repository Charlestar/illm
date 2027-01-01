"""User-facing adapters kept separate from engine ownership and state."""

from illm.api.http_server import (
    IllmThreadingHTTPServer,
    ParsedCompletionRequest,
    create_http_server,
    parse_completion_request,
    post_completions_http,
    serve_http,
)
from illm.api.service_lifecycle import (
    CONTROL_FILE_SCHEMA_VERSION,
    ControlFileData,
    SERVER_STATES,
    ServiceLifecycle,
    ShutdownAudit,
    compute_env_digest,
    is_loopback_base_url,
    publish_control_file,
    read_control_file,
    shutdown_server,
    wait_for_server_ready,
)
from illm.api.streaming_cli import add_streaming_commands, dispatch

__all__ = [
    "CONTROL_FILE_SCHEMA_VERSION",
    "ControlFileData",
    "IllmThreadingHTTPServer",
    "ParsedCompletionRequest",
    "SERVER_STATES",
    "ServiceLifecycle",
    "ShutdownAudit",
    "add_streaming_commands",
    "compute_env_digest",
    "create_http_server",
    "dispatch",
    "is_loopback_base_url",
    "parse_completion_request",
    "post_completions_http",
    "publish_control_file",
    "read_control_file",
    "serve_http",
    "shutdown_server",
    "wait_for_server_ready",
]
