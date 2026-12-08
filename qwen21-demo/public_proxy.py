"""Forward the public demo's fixed HTTP routes to the four-card gateway."""
import argparse
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import BoundedSemaphore


UPSTREAM = "192.168.0.95"
PORT = 18842
MAX_BODY = 16384
MAX_REPLY = 12 * 1024 * 1024
GET_PATHS = {"/", "/healthz", "/v1/examples"}
POST_PATH = "/v1/images/generations"


class DemoProxy(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def do_GET(self):
        if self.path not in GET_PATHS:
            return self.send_error(404)
        self.forward(None)

    def do_POST(self):
        if self.path != POST_PATH:
            return self.send_error(404)
        lengths = self.headers.get_all("Content-Length", [])
        if (self.headers.get("Transfer-Encoding") or len(lengths) != 1
                or not lengths[0].isascii() or not lengths[0].isdecimal()
                or len(lengths[0]) > 5):
            return self.send_error(400)
        size = int(lengths[0])
        if not 1 <= size <= MAX_BODY:
            return self.send_error(413)
        try:
            body = self.rfile.read(size)
        except TimeoutError:
            return self.send_error(408)
        if len(body) != size:
            return self.send_error(400)
        self.forward(body)

    def forward(self, body):
        upstream = HTTPConnection(UPSTREAM, PORT, timeout=100)
        headers = {name: self.headers[name] for name in ("Content-Type", "Authorization")
                   if self.headers.get(name)}
        try:
            upstream.request(self.command, self.path, body=body, headers=headers)
            response = upstream.getresponse()
            payload = response.read(MAX_REPLY + 1)
            if len(payload) > MAX_REPLY:
                return self.send_error(502)
            status = response.status
            content_type = response.getheader("Content-Type", "application/octet-stream")
        except (OSError, HTTPException):
            payload = '{"error":"Image gateway unavailable"}'.encode()
            status = 502
            content_type = "application/json"
        finally:
            upstream.close()

        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(payload)


class Server(ThreadingHTTPServer):
    request_queue_size = 24
    slots = BoundedSemaphore(24)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18841)
    config = parser.parse_args()
    with Server(("0.0.0.0", config.port), DemoProxy) as server:
        server.serve_forever()

