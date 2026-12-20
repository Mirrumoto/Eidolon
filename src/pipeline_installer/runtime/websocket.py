"""Minimal WebSocket client (RFC 6455) using only the standard library, for ComfyUI progress messages."""
from __future__ import annotations

import base64
import hashlib
import os
import socket
import struct
from typing import Optional
from urllib.parse import urlparse

_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class WebSocketError(RuntimeError):
    pass


class WebSocket:
    def __init__(self, url: str, timeout: float = 5.0):
        u = urlparse(url)
        host, port = u.hostname or "127.0.0.1", u.port or 80
        path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._buf = b""
        self._frag_op = 0
        self._frag = b""
        try:
            self._handshake(host, port, path)
        except Exception:
            self._sock.close()
            raise

    def _handshake(self, host: str, port: int, path: str) -> None:
        key = base64.b64encode(os.urandom(16)).decode()
        self._sock.sendall(
            (f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
             f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode()
        )
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = self._sock.recv(4096)
            if not chunk or len(data) > 65536:
                raise WebSocketError("handshake failed")
            data += chunk
        head, _, rest = data.partition(b"\r\n\r\n")
        lines = head.decode("latin1").split("\r\n")
        if len(lines[0].split()) < 2 or lines[0].split()[1] != "101":
            raise WebSocketError(f"server refused the upgrade: {lines[0]}")
        headers = {k.strip().lower(): v.strip() for k, _, v in (ln.partition(":") for ln in lines[1:])}
        expected = base64.b64encode(hashlib.sha1((key + _GUID).encode()).digest()).decode()
        if headers.get("sec-websocket-accept") != expected:
            raise WebSocketError("bad handshake accept key")
        self._buf = rest

    # -- frames ---------------------------------------------------------------
    def _send(self, opcode: int, payload: bytes = b"") -> None:
        mask = os.urandom(4)
        n = len(payload)
        header = bytes([0x80 | opcode])
        if n < 126:
            header += bytes([0x80 | n])
        elif n < 65536:
            header += bytes([0x80 | 126]) + struct.pack(">H", n)
        else:
            header += bytes([0x80 | 127]) + struct.pack(">Q", n)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(header + mask + masked)

    def _parse(self) -> Optional[tuple[bool, int, bytes]]:
        """Take one complete frame from the buffer, or return None if it has not fully arrived."""
        buf = self._buf
        if len(buf) < 2:
            return None
        fin, opcode = bool(buf[0] & 0x80), buf[0] & 0x0F
        masked, length, idx = bool(buf[1] & 0x80), buf[1] & 0x7F, 2
        if length == 126:
            if len(buf) < 4:
                return None
            length, idx = struct.unpack(">H", buf[2:4])[0], 4
        elif length == 127:
            if len(buf) < 10:
                return None
            length, idx = struct.unpack(">Q", buf[2:10])[0], 10
        mask = b""
        if masked:
            if len(buf) < idx + 4:
                return None
            mask, idx = buf[idx : idx + 4], idx + 4
        if len(buf) < idx + length:
            return None
        payload = buf[idx : idx + length]
        if masked:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self._buf = buf[idx + length :]
        return fin, opcode, payload

    def recv_text(self, timeout: float) -> Optional[str]:
        """Return the next text message, or None if nothing arrived within `timeout` seconds."""
        self._sock.settimeout(timeout)
        while True:
            frame = self._parse()
            if frame is None:
                try:
                    chunk = self._sock.recv(65536)
                except socket.timeout:
                    return None
                except OSError as exc:
                    raise WebSocketError(str(exc)) from exc
                if not chunk:
                    raise WebSocketError("connection closed")
                self._buf += chunk
                continue
            fin, opcode, payload = frame
            if opcode == 9:  # ping
                self._send(10, payload)
            elif opcode == 8:
                raise WebSocketError("server closed the connection")
            elif opcode in (1, 2, 0):
                if opcode != 0:
                    self._frag_op, self._frag = opcode, b""
                self._frag += payload
                if fin:
                    op, data, self._frag_op, self._frag = self._frag_op, self._frag, 0, b""
                    if op == 1:
                        return data.decode("utf-8", "replace")
                    # binary frames carry preview images; not needed

    def close(self) -> None:
        try:
            self._send(8)
        except OSError:
            pass
        self._sock.close()
