from urllib.parse import parse_qsl, urlencode

from app.main import app as fastapi_app


class VercelPathMiddleware:
    """Restores original request path when Vercel rewrites /(.*) -> /api/index?__vpath=/$1."""

    def __init__(self, asgi_app):
        self.asgi_app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http":
            qs = scope.get("query_string", b"").decode("latin-1")
            params = parse_qsl(qs, keep_blank_values=True)
            vpath = None
            kept = []
            for k, v in params:
                if k == "__vpath" and vpath is None:
                    vpath = v
                else:
                    kept.append((k, v))

            if vpath is not None:
                norm_path = "/" + vpath.lstrip("/")
                scope = dict(scope)
                scope["path"] = norm_path
                scope["raw_path"] = norm_path.encode("utf-8")
                scope["query_string"] = urlencode(kept).encode("latin-1")
            elif scope.get("path", "").rstrip("/") == "/api/index":
                scope = dict(scope)
                scope["path"] = "/"
                scope["raw_path"] = b"/"

        await self.asgi_app(scope, receive, send)


app = VercelPathMiddleware(fastapi_app)
