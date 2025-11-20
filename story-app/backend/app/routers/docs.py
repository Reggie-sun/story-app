from fastapi import APIRouter, Request

router = APIRouter(tags=["docs"])


@router.get("/docs")
async def list_routes(request: Request):
    """Return a simple overview of every registered route."""
    routes = []
    for route in request.app.routes:
        methods = getattr(route, "methods", None)
        if not methods:
            continue
        routes.append(
            {
                "path": route.path,
                "methods": sorted(m for m in methods if m not in {"HEAD", "OPTIONS"}),
                "name": route.name,
            }
        )
    routes.sort(key=lambda r: r["path"])
    return {"routes": routes}
