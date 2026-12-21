"""Phase 4B smoke: synthetic demo, browser-secret hygiene, compose image, doc links. Offline."""
import re

from scripts import run_synthetic_demo as demo
from src import config as C
from src import scoring as S
from tests.test_phase4a import fixture_context


def test_synthetic_demo(tmp_path, monkeypatch, capsys):
    ctx = fixture_context()
    ctx["chirps_seasonal"]["season_rain_mm"] += ctx["chirps_seasonal"]["admin_pcode"].str[1:].astype(int)
    monkeypatch.setattr(S, "load_context_tables", lambda: ctx)
    before = demo.snapshot()
    assert demo.main(["--keep-out", str(tmp_path / "run")]) == 0
    assert demo.snapshot() == before
    assert (tmp_path / "run" / "bundle" / "manifest.json").is_file()
    assert demo.BANNER in capsys.readouterr().out


def test_frontend_has_no_api_key():
    root = C.ROOT / "frontend"
    files = [p for p in root.rglob("*") if p.is_file() and "node_modules" not in p.parts]
    assert files
    for path in files:
        text = path.read_bytes().decode("utf-8", errors="ignore").lower()
        assert "vite_api_key" not in text and "x-api-key" not in text, path


def test_compose_postgis_18():
    compose = (C.ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "image: postgis/postgis:18-3.7" in compose
    assert "pgdata:/var/lib/postgresql\n" in compose and "/var/lib/postgresql/data" not in compose


def test_doc_links():
    for doc in [C.ROOT / "README.md", *sorted((C.ROOT / "docs").glob("*.md"))]:
        for link in re.findall(r"\]\(([^)\s]+)\)", doc.read_text(encoding="utf-8")):
            target = link.split("#")[0]
            if target and not re.match(r"[a-z]+:", target):
                assert (doc.parent / target).exists(), f"{doc.name}: {link}"
