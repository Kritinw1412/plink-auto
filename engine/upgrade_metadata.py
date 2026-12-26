"""Upgrade queued Plink upload manifests to high-CTR vidIQ YouTube Shorts format.

Adds a clean `thumbnail_headline` field so thumbnails stay razor-sharp while
`youtube.title` uses Hook + 1 emoji + 3 hashtags (<= 98 chars, 100% unique)
and `youtube.description` + FB/IG/TT captions use clean prose + comment CTA.

Only touches `upload_pack/ep01.json` and manifests listed in `schedule_queue.json`.
Does NOT touch `EP201-EP209`, `ep109-ep123_math_cup`, `mode`, `schedule_at`, or `video`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
QUEUE_PATH = ROOT_DIR / "schedule_queue.json"

# Curated crisp headlines, titles, openers, and CTAs for our flagship EP01-EP10
FLAGSHIP_META = {
    "ep01_orbital_prism": {
        "thumbnail_headline": "1 ORB VS\n12 RINGS",
        "name": "Orbital Prism",
        "title": "1 Orb vs 12 Spinning Rings: Can It Escape? \U0001f300 #simulation #satisfying #loop",
        "hook": "Can a single orb escape all 12 spinning rings with zero cheats?",
        "cta": "Wait for Ring 12 — did you catch the seamless loop? Tell us in the comments.",
        "slug": "orbitalprism",
    },
    "ep02_territory_war": {
        "thumbnail_headline": "CYAN VS\nGOLD",
        "name": "Territory War",
        "title": "Cyan vs Gold: 6 Hits Unlocks Super Pierce! \U0001f451 #territorywar #simulation #shorts",
        "hook": "Cyan vs Gold: Who wins this intense Territory War clash?",
        "cta": "Pick your side before watching — did your team win? Drop it in the comments.",
        "slug": "territorywar",
    },
    "ep03_hex_break": {
        "thumbnail_headline": "91 CRYSTAL\nHEXES",
        "name": "Hex Break",
        "title": "Can 1 Orb Shatter All 91 Crystal Hexes? \U0001f4a5 #simulation #satisfying #shorts",
        "hook": "Can 1 bouncing orb shatter every single crystal hex on screen?",
        "cta": "Guess how many hits it takes to crack the gold core — comment below.",
        "slug": "hexbreak",
    },
    "ep04_gravity_slingshot": {
        "thumbnail_headline": "BLACK HOLE\nSURVIVOR",
        "name": "Gravity Slingshot",
        "title": "60 Bodies vs a Black Hole: Only 1 Survives! \U0001f300 #physics #simulation #shorts",
        "hook": "60 orbiting bodies, real Newtonian gravity — which titan survives?",
        "cta": "Watch till the final collision and tell us which orbit surprised you most.",
        "slug": "gravityslingshot",
    },
    "ep05_growing_orb": {
        "thumbnail_headline": "GROWING\nORB",
        "name": "Growing Orb",
        "title": "Every Bounce = +0.45% Area — Wait for 100%! \U0001f525 #simulation #satisfying #shorts",
        "hook": "Every bounce makes this orb grow bigger while playing Korobeiniki.",
        "cta": "At what second did you think it would max out? Drop your guess in the comments.",
        "slug": "growingorb",
    },
    "ep06_laser_splitter": {
        "thumbnail_headline": "LASER\nSPLITTER",
        "name": "Laser Splitter",
        "title": "Cross the Laser = x2 Orbs! Can It Hold 256? \u26a1 #simulation #satisfying #shorts",
        "hook": "Every orb that touches the rotating laser splits into two inside a tiny vault.",
        "cta": "Comment the exact moment the vault gets completely chaotic.",
        "slug": "lasersplitter",
    },
    "ep07_prism_slicer": {
        "thumbnail_headline": "PRISM\nSLICER",
        "name": "Prism Slicer",
        "title": "1 Crystal Sliced x2 Until It Overflows! \U0001f631 #simulation #satisfying #shorts",
        "hook": "One crystal, one sweeping laser — watch the shard count double to 100%.",
        "cta": "Did it fill faster than you expected? Let us know in the comments.",
        "slug": "prismslicer",
    },
    "ep08_merge_tower": {
        "thumbnail_headline": "MERGE\nTOWER",
        "name": "Merge Tower",
        "title": "Same Number = Merge x2! Will It Hit 256? \U0001f3af #simulation #satisfying #shorts",
        "hook": "Honest Suika physics — matching neon orbs merge conserving real momentum.",
        "cta": "Drop your highest predicted tile before the final merge.",
        "slug": "mergetower",
    },
    "ep09_bridge_stress": {
        "thumbnail_headline": "BRIDGE\nSTRESS",
        "name": "Bridge Stress",
        "title": "How Many Orbs Until the Crystal Bridge Snaps? \U0001f4a5 #physics #simulation #shorts",
        "hook": "Every extra orb bends and cracks this crystal bridge a little closer to 100%.",
        "cta": "Guess the exact orb count that snaps the bridge — then check the ending!",
        "slug": "bridgestress",
    },
    "ep10_laser_royale": {
        "thumbnail_headline": "LASER\nROYALE",
        "name": "Laser Royale",
        "title": "Pick a Number 1-48! Shrinking Laser Royale \U0001f3c6 #simulation #satisfying #shorts",
        "hook": "48 numbered orbs, one shrinking ring, one pulsed plasma laser — only 1 wins.",
        "cta": "Pick your number 1-48 before watching — did your orb win? Comment below!",
        "slug": "laserroyale",
    },
}

ARCHETYPES = {
    "war": {
        "keywords": ["war", "vs", "battle", "royale", "duel", "clash", "fight", "cup", "last ", "survive", "king", "army", "predator", "hunt", "siege", "tug", "rps", "paper", "scissors", "crowd", "zombie", "virus", "infect"],
        "templates": [
            "{name}: Who Wins This {metric}Showdown? {emoji} #simulation #satisfying #shorts",
            "{name}: Pick Your Side Before 0:05! {emoji} #simulation #physics #shorts",
            "{name}: Only ONE Survives This Chaos! {emoji} #simulation #satisfying #shorts",
            "Can Anything Stop This in {name}? {emoji} #simulation #physics #loop",
        ],
        "emojis": ["\U0001f451", "\U0001f3c6", "\U0001f525", "\u26a1"],
        "ctas": [
            "Pick your side before 0:05 — did your team win? Drop it in the comments.",
            "Who were you rooting for at the halfway mark? Let us know below.",
            "Call the winner before the finale — were you right? Comment your pick!",
        ],
        "hook_lines": [
            "{name}: Who comes out on top in this honest physics battle?",
            "{name}: Same fair rules, zero cheats — only one side walks away.",
        ],
    },
    "race": {
        "keywords": ["race", "dash", "maze", "escape", "climb", "fall", "drop", "run", "chase", "lane", "track", "course", "path", "slide", "jump", "flight", "speed", "fast", "rush", "hurdle", "gauntlet"],
        "templates": [
            "{name}: Pick Your Winner Before It Starts! {emoji} #simulation #satisfying #shorts",
            "{name}: Wait for That Crazy Photo Finish! {emoji} #simulation #physics #shorts",
            "Can It Beat {name} on Pure Physics? {emoji} #simulation #satisfying #loop",
            "{name}: That Last-Second Comeback Was WILD! {emoji} #simulation #satisfying #shorts",
        ],
        "emojis": ["\U0001f3c6", "\u26a1", "\U0001f525", "\U0001f3af"],
        "ctas": [
            "Pick your lane or contender before the drop — did they win? Comment below!",
            "Did you call that ending at 0:10? Tell us in the comments.",
            "Which second was the biggest upset? Drop the timestamp below.",
        ],
        "hook_lines": [
            "{name}: Pure seeded physics from start to finish — who finishes first?",
            "{name}: No shortcuts, no rigging — watch how the lead changes in real time.",
        ],
    },
    "break": {
        "keywords": ["string", "bridge", "break", "snap", "slice", "laser", "cut", "crack", "shatter", "breach", "wall", "smash", "destroy", "domino", "collapse", "avalanche", "boom", "pop", "crush", "pierce", "explode"],
        "templates": [
            "{name}: Wait Until the Final Break! {emoji} #simulation #satisfying #shorts",
            "{name}: {metric}Tested by Pure Physics! {emoji} #physics #satisfying #shorts",
            "When Does {name} Finally Snap? {emoji} #simulation #satisfying #loop",
            "{name}: Watch the Chain Reaction Explode! {emoji} #simulation #physics #shorts",
        ],
        "emojis": ["\U0001f631", "\U0001f4a5", "\U0001f525", "\u26a1"],
        "ctas": [
            "Guess the exact moment it finally snaps — how close were you? Comment below.",
            "Wait for the final second — was that break satisfying? Tell us below!",
            "How long did you think it would hold? Drop your guess in the comments.",
        ],
        "hook_lines": [
            "{name}: Every impact builds real tension until the final breaking point.",
            "{name}: Honest physics with zero cheats — watch the exact moment it gives way.",
        ],
    },
    "grow": {
        "keywords": ["lift", "grow", "fill", "merge", "tower", "overflow", "tank", "stack", "pile", "heap", "expand", "balloon", "whale", "full", "board", "snake", "flood", "pour", "sand", "bucket", "level", "count", "sum", "math", "rich"],
        "templates": [
            "{name}: How Much Does It Take? {emoji} #simulation #satisfying #shorts",
            "{name}: Wait Till It Hits 100%! {emoji} #simulation #physics #shorts",
            "{name}: {metric}Pushed to the Limit! {emoji} #physics #satisfying #loop",
            "Will {name} Actually Pull It Off? {emoji} #simulation #satisfying #shorts",
        ],
        "emojis": ["\U0001f388", "\U0001f631", "\U0001f3af", "\U0001f525"],
        "ctas": [
            "Guess the final count before the ending — how close were you? Comment below!",
            "Did you expect it to tip over sooner or later? Tell us in the comments.",
            "Drop your prediction before halfway and see if the math agrees.",
        ],
        "hook_lines": [
            "{name}: Watch small steps stack up under real physics until the payoff hits.",
            "{name}: Every single piece adds real weight, volume, or count — wait for the climax.",
        ],
    },
    "motion": {
        "keywords": ["roll", "spin", "bounce", "orbit", "gravity", "pendulum", "top", "wheel", "gear", "wave", "ring", "corner", "aim", "learn", "hit", "sling", "magnet", "spring", "chaos", "drift", "swirl", "ball", "marble"],
        "templates": [
            "{name}: Watch Pure Physics Nail This! {emoji} #physics #satisfying #loop",
            "{name}: Wait for That Impossible Moment! {emoji} #simulation #satisfying #shorts",
            "{name}: Oddly Satisfying Chaos in {metric}Motion! {emoji} #physics #simulation #shorts",
            "Can {name} Really Hit Perfection? {emoji} #simulation #satisfying #loop",
        ],
        "emojis": ["\U0001f300", "\U0001f3af", "\U0001f9e0", "\u26a1"],
        "ctas": [
            "Wait for the final second — did you catch the loop? Tell us in the comments.",
            "Which moment felt the most oddly satisfying? Drop it below.",
            "Pause your guess at 0:30 — did you predict the final pattern? Comment below!",
        ],
        "hook_lines": [
            "{name}: Real equations, zero fakes — watch order emerge from motion.",
            "{name}: One simple physics rule creates a surprisingly hypnotic payoff.",
        ],
    },
    "pattern": {
        "keywords": ["ink", "light", "blink", "sync", "crystal", "cell", "life", "ant", "fish", "flock", "color", "paint", "draw", "line", "grid", "art", "pixel", "wave", "sound", "music", "note", "bloom", "grow", "coral", "frost", "leaf", "mirror", "prism", "star"],
        "templates": [
            "{name}: Watch the Pattern Take Over! {emoji} #simulation #satisfying #loop",
            "{name}: Simple Rules, Insane Result! {emoji} #physics #satisfying #shorts",
            "{name}: Wait Until Everything Syncs Up! {emoji} #simulation #satisfying #shorts",
            "{name}: This Coded Pattern Is Hypnotic! {emoji} #simulation #physics #loop",
        ],
        "emojis": ["\U0001f9e0", "\U0001f300", "\u2728", "\U0001f525"],
        "ctas": [
            "Did your eyes catch the exact moment the pattern clicked? Comment below.",
            "Wait for the loop — what does the final pattern remind you of?",
            "Simple math or pure art? Drop your take in the comments.",
        ],
        "hook_lines": [
            "{name}: Zero pre-baked animation — every pixel obeys real rules from frame one.",
            "{name}: Watch a handful of simple rules evolve into something mesmerizing.",
        ],
    },
}


def pick_archetype(name: str, raw_desc: str) -> str:
    n_low = name.lower()
    d_low = raw_desc.lower()
    scores = {}
    for key, cfg in ARCHETYPES.items():
        # Weight episode title/name 4x higher than description keywords
        scores[key] = sum(4 for kw in cfg["keywords"] if kw in n_low) + sum(1 for kw in cfg["keywords"] if kw in d_low)
    best = max(scores, key=lambda k: (scores[k], k == "break", k == "war", k == "motion"))
    if scores[best] == 0:
        return "motion"
    return best


def clean_raw_description(desc: str) -> str:
    # Remove trailing hashtag block & slogan repetition
    lines = []
    for ln in desc.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            continue
        if s.lower() == "coded simulations. watch till the end.":
            continue
        lines.append(s)
    text = " ".join(lines)
    # Strip Duet docstring headers like "Honest rules *", "Honest rules (...) *"
    text = re.sub(r"^honest rules\s*(\([^)]*\))?\s*\*\s*", "", text, flags=re.I)
    text = re.sub(r"^honest rules\s*[:\-]\s*", "", text, flags=re.I)
    text = re.sub(r"\s*\*\s*", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Fix awkward trailing ellipsis cut mid-word/phrase
    if text.endswith("..."):
        cut = text[:-3].rstrip()
        last_sent = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        if last_sent > 55:
            text = cut[: last_sent + 1]
        else:
            text = cut.rstrip(" ,;:-") + "."
    if text and text[-1] not in ".!?":
        text += "."
    return text


def extract_metric_hint(text: str) -> str:
    m = re.search(r"\b(\d{1,4}\s+(?:strings?|orbs?|balls?|marbles?|fish|ants?|lights?|tanks?|tops?|cells?|rocks?|hexes?|rings?|layers?|blocks?|pieces?|tiles?|lanes?|shots?|balloons?))\b", text, re.I)
    if m:
        return f"{m.group(1).title()} "
    return ""


def make_short_headline(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9\s\-&]", "", name).strip().upper()
    clean = re.sub(r"\s+", " ", clean)
    words = clean.split()
    if len(words) <= 2:
        return clean
    if len(words) == 3:
        if len(clean) <= 15:
            return f"{words[0]}\n{words[1]} {words[2]}"
        return f"{words[0]} {words[1]}\n{words[2]}"
    if clean == "ROCK PAPER SCISSORS WAR":
        return "RPS WAR"
    mid = len(words) // 2
    return " ".join(words[:mid]) + "\n" + " ".join(words[mid:])


def make_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())[:20] or "simulation"


def build_title(
    name: str,
    arch_key: str,
    metric: str,
    ep_idx: int,
    used_titles: set[str],
    ep_num: int,
) -> str:
    cfg = ARCHETYPES[arch_key]
    templates = cfg["templates"]
    emojis = cfg["emojis"]

    for offset in range(len(templates) + 4):
        tmpl = templates[(ep_idx + offset) % len(templates)]
        emoji = emojis[(ep_idx + offset) % len(emojis)]
        m_use = metric if (offset < 2 and metric) else ""
        # Skip metric-dependent templates when no clean metric is available
        if "{metric}" in tmpl and not m_use and ("Tested by" in tmpl or "Pushed to" in tmpl):
            continue
        title = tmpl.format(name=name, metric=m_use, emoji=emoji)
        title = re.sub(r"\s+", " ", title).strip()
        if len(title) > 98 and m_use:
            title = re.sub(r"\s+", " ", tmpl.format(name=name, metric="", emoji=emoji)).strip()
        if len(title) > 98:
            # Trim hashtags slightly if episode name is unusually long
            title = re.sub(r"#\S+\s+#\S+\s+#\S+$", "#simulation #satisfying #shorts", title)
        if len(title) > 98:
            short_n = " ".join(name.split()[:3])
            title = re.sub(r"\s+", " ", tmpl.format(name=short_n, metric="", emoji=emoji)).strip()
        if title not in used_titles and len(title) <= 98:
            used_titles.add(title)
            return title

    # Guaranteed unique fallback
    emoji = emojis[ep_idx % len(emojis)]
    fb = f"{name} (EP.{ep_num:02d}): Wait for the Ending! {emoji} #simulation #satisfying #shorts"
    used_titles.add(fb)
    return fb


CORE_TAGS = [
    "physics",
    "simulation",
    "loop",
    "satisfying",
    "shorts",
    "plink",
    "oddly satisfying",
    "physics simulation",
    "satisfying simulation",
    "satisfying loop",
    "satisfying video",
    "youtube shorts",
    "coded simulation",
    "asmr",
    "relaxing",
    "satisfying animation",
]

ARCHETYPE_TAGS = {
    "war": ["territory war", "battle simulation", "who wins", "vs simulation"],
    "race": ["marble race", "physics race", "race simulation", "satisfying race"],
    "break": ["satisfying destruction", "chain reaction", "laser simulation", "breaking physics"],
    "grow": ["growing ball", "merge simulation", "overflow simulation", "satisfying physics"],
    "motion": ["bouncing ball", "gravity simulation", "elastic collision", "pendulum physics"],
    "pattern": ["procedural art", "cellular automata", "visual math", "generative art"],
}


def build_tags(name: str, arch_key: str, ep_id: str, max_chars: int = 440) -> list[str]:
    """Build vidIQ-optimized spaced tags strictly under YouTube's 500-char limit."""
    ep_tag = re.sub(r"\s+", " ", name.lower()).strip()
    candidates: list[str] = []
    # 1. Core high-score green tags (verified 71-76 in vidIQ)
    candidates.extend(CORE_TAGS[:7])
    # 2. Spaced episode-specific keywords
    if ep_tag and ep_tag != "plink":
        candidates.append(ep_tag)
    if ep_id == "ep02_territory_war":
        candidates.append("territory wars")
    # 3. Archetype search phrases
    candidates.extend(ARCHETYPE_TAGS.get(arch_key, ARCHETYPE_TAGS["motion"]))
    # 4. Remaining core multi-word high-relevance tags
    candidates.extend(CORE_TAGS[7:])

    seen: set[str] = set()
    final_tags: list[str] = []
    cur_len = 0
    for raw in candidates:
        t = re.sub(r"\s+", " ", raw.strip().lower())
        if not t or t == "oddlysatisfying" or t in seen:
            continue
        add_len = len(t) if not final_tags else (len(t) + 1)
        if cur_len + add_len > max_chars:
            continue
        seen.add(t)
        final_tags.append(t)
        cur_len += add_len
    return final_tags


def trim_tiktok_caption(text: str, limit: int = 215) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    sp = cut.rfind(" ")
    if sp > 120:
        cut = cut[:sp]
    return cut.rstrip(" ,;—-") + "…"


def upgrade_all() -> None:
    q = json.loads(QUEUE_PATH.read_text(encoding="utf-8"))
    paths: list[Path] = []
    ep01 = ROOT_DIR / "upload_pack" / "ep01.json"
    if ep01.exists():
        paths.append(ep01)
    for it in q.get("items", []):
        p = ROOT_DIR / it["manifest"]
        if p.exists() and p not in paths:
            paths.append(p)

    used_titles: set[str] = set()
    upgraded = 0
    samples: list[tuple[str, str, str, str]] = []

    for idx, mp in enumerate(paths):
        man = json.loads(mp.read_text(encoding="utf-8"))
        ep_id = str(man.get("episode", mp.stem))
        old_title = str(man.get("youtube", {}).get("title", "")).strip()
        old_desc = str(man.get("youtube", {}).get("description", "")).strip()

        # Extract clean mechanic block if running idempotently on an already-upgraded manifest
        desc_paras = [p.strip() for p in old_desc.split("\n\n") if p.strip() and not p.strip().startswith("#")]
        raw_mechanic_src = desc_paras[1] if len(desc_paras) >= 3 else old_desc

        m_ep = re.search(r"ep(\d+)", ep_id, re.I)
        ep_num = int(m_ep.group(1)) if m_ep else (idx + 1)

        if ep_id in FLAGSHIP_META:
            fm = FLAGSHIP_META[ep_id]
            name = fm["name"]
            new_title = fm["title"]
            used_titles.add(new_title)
            thumb_hl = fm["thumbnail_headline"]
            hook_line = fm["hook"]
            mechanic = clean_raw_description(raw_mechanic_src)
            cta = fm["cta"]
            slug = fm["slug"]
            arch_key = pick_archetype(name, mechanic)
        else:
            # Recover clean episode name (handles both fresh & previously upgraded manifests)
            if man.get("thumbnail_headline"):
                raw_name = str(man["thumbnail_headline"]).replace("\n", " ").title()
                if raw_name.upper() == "RPS WAR":
                    raw_name = "Rock Paper Scissors War"
                name = re.sub(r"\s+", " ", raw_name).strip()
            else:
                name = re.split(r"\s*[|—–:]\s*", old_title)[0].strip()
                name = re.sub(r"\s+", " ", name)

            mechanic = clean_raw_description(raw_mechanic_src)
            arch_key = pick_archetype(name, mechanic)
            arch = ARCHETYPES[arch_key]
            metric = extract_metric_hint(mechanic)
            new_title = build_title(name, arch_key, metric, idx, used_titles, ep_num)
            thumb_hl = man.get("thumbnail_headline") or make_short_headline(name)
            hook_line = arch["hook_lines"][idx % len(arch["hook_lines"])].format(name=name)
            cta = arch["ctas"][idx % len(arch["ctas"])]
            slug = make_slug(name)

        # Keep descriptions concise, natural, and free of raw docstring junk
        if mechanic.lower().startswith(name.lower()):
            body_desc = f"{hook_line}\n\n{mechanic}\n\n{cta}"
        else:
            body_desc = f"{hook_line}\n\n{mechanic}\n\n{cta}"

        yt_hashtags = f"#{slug} #satisfying #simulation #physics #oddlysatisfying #loop #shorts"
        reel_hashtags = f"#{slug} #satisfying #simulation #physics #oddlysatisfying #loop #reels"
        tt_hashtags = "#satisfying #simulation #physics #loop"

        man["thumbnail_headline"] = thumb_hl
        man["youtube"]["title"] = new_title
        man["youtube"]["description"] = f"{body_desc}\n\n{yt_hashtags}"
        man["youtube"]["tags"] = build_tags(name, arch_key, ep_id)

        if "facebook" in man:
            man["facebook"]["caption"] = f"{hook_line}\n\n{mechanic}\n\n{cta}\n\n{reel_hashtags}"
        if "instagram" in man:
            man["instagram"]["caption"] = f"{hook_line}\n\n{mechanic}\n\n{cta}\n\n{reel_hashtags}"
        if "tiktok" in man:
            tt_body = f"{hook_line} {cta}"
            tt_max = 215 - len(tt_hashtags) - 1
            man["tiktok"]["caption"] = f"{trim_tiktok_caption(tt_body, tt_max)} {tt_hashtags}"

        mp.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        upgraded += 1
        if ep_id in ("ep02_territory_war", "ep11_last_string", "ep12_lane_race", "ep13_rps_war", "ep55_lift_off", "ep105_every_roll", "ep108_math_cup"):
            samples.append((ep_id, old_title, new_title, thumb_hl.replace("\n", " / ")))

    print(f"Upgraded {upgraded} manifest(s). Unique titles: {len(used_titles)}.")
    for eid, ot, nt, hl in samples:
        print(f"  [{eid}] HL='{hl}'\n    NEW ({len(nt)}c): {nt}")


if __name__ == "__main__":
    upgrade_all()
