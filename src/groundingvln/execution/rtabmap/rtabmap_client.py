"""Small RPC client for the out-of-process RTAB-Map RGB-D service.

Habitat and RTAB-Map have independent native dependency stacks.  The
navigation process therefore sends aligned RGB and metric depth to a headless
C++ sidecar instead of loading RTAB-Map into every Habitat worker.
"""

from __future__ import annotations

import base64
import json
import socket
import struct
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

RTABMAP_RGBD_CLIENT_VERSION = 1
_PACKET_HEADER = struct.Struct("!Q")


def _encode_rgb(rgb: np.ndarray, quality: int) -> str:
    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB input, got {array.shape}")
    array = np.clip(array[:, :, :3], 0, 255).astype(np.uint8)
    success, encoded = cv2.imencode(
        ".jpg",
        cv2.cvtColor(array, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, int(quality)],
    )
    if not success:
        raise RuntimeError("Failed to JPEG-encode RTAB-Map RGB input")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _encode_depth(depth_m: np.ndarray) -> str:
    """Encode metric depth losslessly at millimetre precision."""

    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f"Expected HxW depth input, got {depth.shape}")
    valid = np.isfinite(depth) & (depth > 0.0)
    millimetres = np.zeros(depth.shape, dtype=np.uint16)
    millimetres[valid] = np.clip(np.rint(depth[valid] * 1000.0), 1.0, 65535.0).astype(np.uint16)
    success, encoded = cv2.imencode(".png", millimetres)
    if not success:
        raise RuntimeError("Failed to PNG-encode RTAB-Map depth input")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _recv_exact(connection: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = int(size)
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            raise ConnectionError("RTAB-Map server closed the connection")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


@dataclass
class RtabmapRgbdRpcClient:
    """Length-framed JSON client with compressed RGB-D payloads."""

    endpoint: str = "127.0.0.1:18993"
    timeout_s: float = 10.0
    jpeg_quality: int = 95
    session_id: str | None = None

    def __post_init__(self) -> None:
        self._address = self._parse_endpoint(self.endpoint)
        self._connection: socket.socket | None = None
        self.session_id = self.session_id or uuid.uuid4().hex
        if float(self.timeout_s) <= 0.0:
            raise ValueError("RTAB-Map RPC timeout must be positive")
        if not 1 <= int(self.jpeg_quality) <= 100:
            raise ValueError("RTAB-Map JPEG quality must be in [1, 100]")

    @staticmethod
    def _parse_endpoint(endpoint: str) -> tuple[str, int]:
        text = str(endpoint).strip()
        if ":" not in text:
            raise ValueError("RTAB-Map endpoint must be HOST:PORT")
        host, port_text = text.rsplit(":", 1)
        if not host:
            raise ValueError("RTAB-Map endpoint host is empty")
        port = int(port_text)
        if not 1 <= port <= 65535:
            raise ValueError("RTAB-Map endpoint port is out of range")
        return host, port

    def _connect(self) -> socket.socket:
        if self._connection is None:
            connection = socket.create_connection(
                self._address,
                timeout=float(self.timeout_s),
            )
            connection.settimeout(float(self.timeout_s))
            self._connection = connection
        return self._connection

    def _drop_connection(self) -> None:
        connection, self._connection = self._connection, None
        if connection is not None:
            try:
                connection.close()
            except OSError:
                pass

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        connection = self._connect()
        try:
            connection.sendall(_PACKET_HEADER.pack(len(encoded)) + encoded)
            response_size = _PACKET_HEADER.unpack(_recv_exact(connection, _PACKET_HEADER.size))[0]
            if response_size > 16 * 1024 * 1024:
                raise RuntimeError(
                    f"RTAB-Map response is unexpectedly large: {response_size} bytes"
                )
            response = json.loads(_recv_exact(connection, response_size))
        except Exception:
            self._drop_connection()
            raise
        if not bool(response.get("ok")):
            raise RuntimeError(
                f"RTAB-Map server rejected request: {response.get('error', 'unknown error')}"
            )
        return response

    def ping(self) -> dict[str, Any]:
        return self._request(
            {
                "op": "ping",
                "client_version": RTABMAP_RGBD_CLIENT_VERSION,
            }
        )

    def frame(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsic: np.ndarray,
        frame_index: int,
        *,
        reset: bool,
        timestamp_s: float | None = None,
        camera_height_m: float = 1.2,
        sensor_pitch_deg: float = 0.0,
        parameters: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        rgb_array = np.asarray(rgb)
        depth_array = np.asarray(depth_m, dtype=np.float32)
        height, width = rgb_array.shape[:2]
        if depth_array.shape != (height, width):
            raise ValueError(
                "RTAB-Map RGB/depth dimensions differ: "
                f"{rgb_array.shape[:2]} vs {depth_array.shape}"
            )
        request: dict[str, Any] = {
            "op": "reset" if reset else "frame",
            "session_id": str(self.session_id),
            "frame_index": int(frame_index),
            "timestamp_s": float(time.monotonic() if timestamp_s is None else timestamp_s),
            "width": int(width),
            "height": int(height),
            "intrinsic": np.asarray(intrinsic, dtype=float).reshape(3, 3).tolist(),
            "rgb_jpeg": _encode_rgb(rgb_array, self.jpeg_quality),
            "depth_mm_png": _encode_depth(depth_array),
            "client_version": RTABMAP_RGBD_CLIENT_VERSION,
        }
        if reset:
            request.update(
                {
                    "camera_height_m": float(camera_height_m),
                    "sensor_pitch_deg": float(sensor_pitch_deg),
                    "parameters": {
                        str(key): str(value) for key, value in dict(parameters or {}).items()
                    },
                }
            )
        return self._request(request)

    def close(self) -> None:
        if self._connection is not None:
            try:
                self._request({"op": "close", "session_id": str(self.session_id)})
            except Exception:  # noqa: BLE001 - close must remain best-effort
                self._drop_connection()
        self._drop_connection()
