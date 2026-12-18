"""aos31 — 'Architect of Silence' 31문항 재현 파이프라인.

단계: sampling → personas → prompts/conditions → runner(clients) → scoring → spr/analyze.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "out"
NPK_REVISION = "ada0f5b53a38bb5a30cce09358adde883c1ab63a"
