"""Le skill del progetto (.claude/skills) sono valide, corte e non invecchiano in silenzio.

Una skill è documentazione che un agente esegue: se cita un file che non esiste più, o una sezione che ha
cambiato titolo, fa sbagliare chi la segue. Questi controlli sono meccanici; se una skill sia *utile* lo
dicono le prove con e senza (evals/ accanto a ogni skill).

    pytest tests/test_skills.py                         # le skill del repository
    SKILLS_DIR=/altra/cartella pytest test_skills.py    # una cartella di bozze
"""

from __future__ import annotations

import itertools
import json
import os
import re
import unicodedata
import warnings
from pathlib import Path

import pytest

REPO = Path(os.environ.get("SKILLS_REPO", Path(__file__).resolve().parents[1]))
SKILLS_DIR = Path(os.environ.get("SKILLS_DIR", REPO / ".claude" / "skills"))
SKILLS = sorted(p.parent for p in SKILLS_DIR.glob("*/SKILL.md"))

# Limiti della specifica Agent Skills (agentskills.io/specification) e della documentazione di Claude Code.
MAX_NAME = 64
MAX_DESCRIPTION = 1024
# Dopo una compattazione Claude Code tiene i primi 5.000 token di ogni skill: oltre, le regole spariscono. In
# italiano un token vale circa 3,5 caratteri; si sta larghi, perché un corpo breve si legge anche meglio.
MAX_BODY_CHARS = 10_000
# Nessun metadato fuori dalla specifica: una skill del progetto non pre-approva strumenti e non registra hook.
ALLOWED_KEYS = {"name", "description", "license", "metadata", "compatibility"}
# File previsti da webapp/docs/contratti.md che le skill citano già: togliere le voci man mano che esistono.
TO_BE_CREATED = {"webapp/tests/quadro-demo.html"}

LINK = re.compile(r"\]\((?!https?://|#)([^)#\s]+)(?:#[^)]*)?\)")
REPO_PATH = re.compile(
    r"`((?:webapp|gpt|tests|scripts|experiments|reference)/[\w./-]+\.(?:md|m?js|py|css|html|json))`"
)
COMMAND_PATH = re.compile(
    r"(?:node(?: --test)?|python3?|pytest)[^\n`]*?\s((?:webapp|scripts|tests)/[\w./*-]+\.(?:mjs|py))"
)
# `webapp/docs/contratti.md`, "Palcoscenico" e "Quadri": un documento e le sezioni in cui guardare.
SECTIONS = re.compile(
    r'`(?:webapp/)?((?:docs/)?[\w-]+\.md)`[,:]?\s+\(?(?:con\s+)?((?:"[^"]+"(?:\s*,\s*|\s+e\s+)?)+)'
)
INVISIBLE = {"Cf", "Co", "Cn"}


def split(skill: Path) -> tuple[dict[str, str], str]:
    text = (skill / "SKILL.md").read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.DOTALL)
    assert match, f"{skill.name}: manca il frontmatter tra due righe '---'"
    fields: dict[str, str] = {}
    for line in match.group(1).splitlines():
        key, sep, value = line.partition(":")
        assert sep and re.fullmatch(r"[a-z-]+", key), (
            f"{skill.name}: riga del frontmatter non leggibile: {line!r}"
        )
        fields[key] = value.strip()
    return fields, match.group(2)


def markdown_files(skill: Path) -> list[Path]:
    return sorted(skill.rglob("*.md"))


def test_there_are_skills():
    assert SKILLS, f"nessuna skill in {SKILLS_DIR}"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.name)
def test_frontmatter(skill: Path):
    fields, _ = split(skill)
    assert set(fields) <= ALLOWED_KEYS, f"campi non ammessi: {set(fields) - ALLOWED_KEYS}"
    assert fields["name"] == skill.name, "il nome deve coincidere con la cartella"
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", fields["name"]) and len(fields["name"]) <= MAX_NAME
    description = fields["description"]
    assert 120 <= len(description) <= MAX_DESCRIPTION, f"descrizione di {len(description)} caratteri"
    assert "<" not in description and ">" not in description, "niente parentesi angolari nella descrizione"
    assert ": " not in description, (
        "due punti seguiti da spazio: il lettore YAML li prende per un altro campo"
    )
    assert "Usala" in description, "la descrizione deve dire quando usarla"
    assert LEFT_OUT.search(description), "la descrizione deve dire che cosa resta fuori"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.name)
def test_body_is_short_and_complete(skill: Path):
    _, body = split(skill)
    assert len(body) <= MAX_BODY_CHARS, f"corpo di {len(body)} caratteri: sposta i dettagli in references/"
    assert "[F4" not in body and "TODO" not in body, "segnaposto non risolto"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.name)
def test_links_and_references(skill: Path):
    _, body = split(skill)
    linked = {(skill / target).resolve() for target in LINK.findall(body)}
    missing = [str(p) for p in linked if not p.exists()]
    assert not missing, f"link rotti in SKILL.md: {missing}"
    references = (
        {p.resolve() for p in (skill / "references").glob("*")} if (skill / "references").exists() else set()
    )
    assert references <= linked, f"file mai citati da SKILL.md: {[p.name for p in references - linked]}"
    for path in markdown_files(skill):
        for target in LINK.findall(path.read_text(encoding="utf-8")):
            assert (path.parent / target).exists(), f"{path.name}: link rotto {target}"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.name)
def test_paths_and_commands_exist(skill: Path):
    problems = []
    for path in markdown_files(skill):
        text = path.read_text(encoding="utf-8")
        for target in REPO_PATH.findall(text) + COMMAND_PATH.findall(text):
            if "*" in target:
                if not list(REPO.glob(target)):
                    problems.append(f"{path.name}: {target}")
            elif target not in TO_BE_CREATED and not (REPO / target).exists():
                problems.append(f"{path.name}: {target}")
    assert not problems, f"file o comandi citati che non esistono: {problems}"


def test_planned_files_leave_the_list():
    """Un avviso, non un errore: chi crea il file previsto di solito non è chi mantiene questo test."""
    for target in sorted(TO_BE_CREATED):
        if (REPO / target).exists():
            warnings.warn(f"{target} ora esiste: toglilo da TO_BE_CREATED", stacklevel=2)


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.name)
def test_cited_sections_exist(skill: Path):
    """Le skill rimandano ai documenti per titolo di sezione: se cambia il titolo, cambia il rimando."""
    problems = []
    for path in markdown_files(skill):
        for name, titles in SECTIONS.findall(path.read_text(encoding="utf-8")):
            document = next(
                (p for p in (REPO / "webapp" / name, REPO / "webapp" / "docs" / name) if p.exists()), None
            )
            if document is None:
                continue  # un documento che manca lo segnala test_paths_and_commands_exist
            text = document.read_text(encoding="utf-8").casefold()
            for title in re.findall(r'"([^"]+)"', titles):
                if " ".join(title.split()).casefold() not in text:
                    problems.append(f"{path.name}: {name}, {title}")
    assert not problems, f"sezioni citate che non esistono: {problems}"


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.name)
def test_nothing_hidden(skill: Path):
    """Niente che un agente legge e una persona non vede: invisibili, commenti, comandi al caricamento."""
    for path in sorted(p for p in skill.rglob("*") if p.is_file()):
        text = path.read_text(encoding="utf-8")
        hidden = [f"U+{ord(c):04X}" for c in text if unicodedata.category(c) in INVISIBLE]
        assert not hidden, f"{path.name}: caratteri invisibili {hidden[:5]}"
        if path.suffix == ".md":
            assert "<!--" not in text, f"{path.name}: commento HTML"
            assert not re.search(r"(^|\s)!`|^```!", text, re.MULTILINE), (
                f"{path.name}: comando eseguito al caricamento"
            )
        if path.name == "SKILL.md":
            replaced = re.findall(r"\$(?:\d|ARGUMENTS\b|\{(?:CLAUDE_|user_config))", text)
            assert not replaced, f"{replaced}: Claude Code li sostituisce quando la skill si carica"


STOP = re.compile(
    r"alla|alle|anche|appena|cioè|come|copre|cosa|dalla|dell|della|delle|dentro|deve|dice|dire|dove|fuori|"
    r"lavoro|loro|nell|nella|nelle|nessuno|ogni|perché|prima|quando|quei|quella|quello|questa|resta|senza|"
    r"serve|solo|sono|spiega|sulla|sulle|tutti|usala|verso|webapp"
)
LEFT_OUT = re.compile(r"\bNon (?:copre|spiega|serve|misura|valuta)\b")


def _words(skill: Path) -> set[str]:
    """Le parole con cui una descrizione chiede di scattare, senza la frase finale con i rimandi."""
    description = LEFT_OUT.split(split(skill)[0]["description"])[0]
    return {w for w in re.findall(r"[a-zàèéìòù]{4,}", description.lower()) if not STOP.fullmatch(w)}


def test_descriptions_do_not_overlap():
    """Due descrizioni troppo simili si rubano le attivazioni: si uniscono o si chiarisce il confine."""
    used = {skill.name: _words(skill) for skill in SKILLS}
    for a, b in itertools.combinations(used, 2):
        common = used[a] & used[b]
        shared = len(common) / max(1, min(len(used[a]), len(used[b])))
        assert shared < 0.35, f"{a} e {b} condividono il {shared:.0%} delle parole: {sorted(common)}"


def test_evals():
    """Le prove, nei formati di skill-creator: esempi che la fanno scattare, quasi-esempi, compiti."""
    names = {s.name for s in SKILLS}
    for skill in SKILLS:
        trigger = json.loads((skill / "evals" / "trigger.json").read_text(encoding="utf-8"))
        yes = [case for case in trigger if case["should_trigger"]]
        no = [case for case in trigger if not case["should_trigger"]]
        assert len(yes) >= 4 and len(no) >= 3, f"{skill.name}: servono almeno 4 esempi e 3 quasi-esempi"
        assert all(case["expected_skill"] == skill.name for case in yes)
        for case in no:  # None = nessuna skill; altrimenti il nome di quella giusta
            assert case["expected_skill"] in {None} | names - {skill.name}, f"{skill.name}: {case}"
        evals = json.loads((skill / "evals" / "evals.json").read_text(encoding="utf-8"))
        assert evals["skill_name"] == skill.name
        assert len(evals["evals"]) >= 2 and all(len(case["expectations"]) >= 2 for case in evals["evals"])
