"""A small local web page with the 3D model and the live position of the camera."""
import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

PAGE = Path(__file__).with_name("viewer.html")


class Viewer:
    """host="0.0.0.0" opens the page for other devices in the same network, for example a phone."""

    def __init__(self, store, port=8000, host="127.0.0.1"):
        self.store = store
        self.news = threading.Condition()
        self.count, self.message = 0, None
        viewer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                viewer.answer(self)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        self.url = f"http://{host}:{self.server.server_port}"

    def start(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self.url

    def move_camera(self, c2w, K=None, size=None, ok=True, info=""):
        """K and size (width, height) give the shape of the camera. With ok=False c2w can be None."""
        pose = {"ok": bool(ok), "info": info}
        for name, value in (("c2w", c2w), ("K", K), ("size", size)):
            pose[name] = None if value is None else np.asarray(value, float).ravel().tolist()
        with self.news:
            self.count, self.message = self.count + 1, json.dumps(pose)
            self.news.notify_all()

    def answer(self, request):
        path = request.path.split("?")[0]
        if path == "/":
            self.send(request, "text/html; charset=utf-8", PAGE)
        elif path == "/model.ply":
            self.send(request, "application/octet-stream", self.store.model)
        elif path == "/events":
            self.send_events(request)
        else:
            request.send_error(404)

    def send(self, request, kind, file):
        request.send_response(200)
        request.send_header("Content-Type", kind)
        request.send_header("Content-Length", str(file.stat().st_size))
        request.end_headers()
        with open(file, "rb") as f:
            shutil.copyfileobj(f, request.wfile)

    def send_events(self, request):
        request.send_response(200)
        request.send_header("Content-Type", "text/event-stream")
        request.send_header("Cache-Control", "no-store")
        request.end_headers()
        text, seen = ": hello\n\n", 0
        while True:
            try:
                request.wfile.write(text.encode())
                request.wfile.flush()
            except ConnectionError:  # the page was closed
                return
            # a slow page gets only the newest position, nothing waits in a queue
            with self.news:
                changed = self.news.wait_for(lambda: self.count > seen, timeout=10)
                seen = self.count
                text = f"data: {self.message}\n\n" if changed else ": still here\n\n"
