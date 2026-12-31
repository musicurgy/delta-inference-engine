#!/usr/bin/env python3
"""setup_panel.py - what the web page's Setup card and the first start share: the models this PC can load, the one setting
file, the check of a custom model, and the rollback after a start that failed.  Standard library only.

  delta-settings.json (repository folder, not in git): {"mode": "fast|balanced|exact" (or none), "multi_gpu": true|false, "pending": ...,
    "repeat_text": "on|off" (or none: automatic),
    "phone": true|false, "phone_key": "<the API key the phone switch made>", "auto_pause_mib": N,
    "web_search": {"search": "off|keenable|brave|tavily|searxng", "fetch": true|false, "keys": {"brave": "...", ...},
                   "searxng_url": "http://..."}}
  model-choice.txt stays the model's one source, as for Choose Model.bat.
  python setup_panel.py --rollback    after a failed start: put the model back that last started (exit 0 = put back)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gguf_head  # noqa: E402
import pick_model as P  # noqa: E402
import update_check  # noqa: E402

ROOT = P.ROOT
SETTINGS = os.path.join(ROOT, "delta-settings.json")
# the route bias of each choice on the page ("balanced" = Quality).  Fast = the checkpoint's own setting
# (ds41_local.checkpoint_speed: 1017 flat 0.28), Quality = flat 0.10, Most exact = 0
MODES = {"fast": "speed mode", "balanced": "0.10", "exact": "0"}
# a checkpoint with one setting (1214; ds41_local.route_bias_choice): Standard = what the launcher picks for this PC,
# and Most exact.  Standard is never saved: choosing it takes the saved choice away.  A saved Quality shows as a third choice
# where Standard skips light experts (modes_of): it keeps the skip off (ds41_local.saved_quality_env)
MODES_ONE = {"auto": "the launcher's", "exact": "0"}
ONE_SETTING = ("1214",)      # = ds41_local.ONE_SETTING
# Measured on the 0.95 release engine, RTX 3090, real RAM: general-text top-1 agreement with DeepSeek's own model and
# greedy writing tok/s, at 192 / 128 / 96 / 64 GB.  None = not measured.  Exact routing agrees the same at any RAM size.
MEASURED = {
    "UD-IQ2_XXS": {"fast": [(91.1, 43.7), (90.5, 43.7), (89.5, 41.6), (87.8, 36.2)],
                   "balanced": [(92.5, 36.5), (91.9, 37.0), (91.6, 35.4), (90.1, 28.9)],
                   "exact": [(93.1, 32.5), (93.1, 26.0), (93.1, 20.0), (93.1, 11.5)]},
    "UD-IQ1_M": {"fast": [(89.4, 48.1), (None, 46.6), (89.6, 46.2), (87.7, 41.5)],
                 "balanced": [None, None, (90.0, 40.2), (89.9, 35.2)],
                 "exact": [(91.2, None), (91.2, None), (91.2, 26.1), (91.2, 15.8)]},
    "UD-IQ1_S": {"fast": [(89.1, 49.8), (None, 48.9), (87.9, 48.5), (86.6, 45.0)],
                 "balanced": [None, None, (89.6, 43.9), (88.8, 40.3)],
                 "exact": [(90.0, None), (90.0, None), (90.0, 32.5), (90.0, 20.0)]},
    "UD-IQ3_XXS": {"fast": [(93.0, 27.1), (92.1, 25.8), (None, 23.2), (None, 18.7)],
                   "balanced": [(95.0, 22.8), (93.4, 22.9), None, None],
                   "exact": [(95.5, 17.4), (95.5, 12.9), None, None]},
}


# Other checkpoints (the table above is 1017's).  1214 (12-21, the real launcher, RTX 3090): speed only - its agreement
# was measured another way (teacher-forced with 1214's own answers, pick_model.UNSLOTH_BY_CK), not per mode and RAM.
# "auto" = Standard, what the launcher picks; the speeds are pick_model.SPEED_1214 and SPEED_1214_1BIT
MEASURED_BY_CK = {
    "1017": MEASURED,
    "1214": {"UD-IQ2_XXS": {"auto": [(None, x) for x in P.SPEED_1214]},
             "UD-IQ1_M": {"auto": [None, None, *((None, x) for x in P.SPEED_1214_1BIT)]},
             "UD-IQ3_XXS": {"auto": [None if x == "-" else (None, float(x)) for x in P.Q3_1214["tps"].split(" / ")]}},
}


def _quant(model_id: str):
    up = os.path.basename(str(model_id or "")).upper()
    return next((q for q in MEASURED if q in up), None)


def _ck_of(model_id, cid=None):
    """the checkpoint of a menu row: `cid`, else the file name's (or stamp's), else the active one"""
    if cid:
        return cid
    try:
        got = P.ckpt.which(os.path.basename(str(model_id or "")) or "-", P.TABLE, meta=False)[0]
    except Exception:   # noqa: BLE001
        got = None
    return got or P.CK["id"]


def skips_light(model_id, ram, cid=None) -> bool:
    """does Standard skip light experts that are not on the card?  Not with a 1-bit file or UD-IQ2_XXS under LOW_RAM_GB
    (ds41_local.low_ram_bias)"""
    small = ram is not None and ram < P.LOW_RAM_GB and _quant(model_id) in ("UD-IQ1_M", "UD-IQ1_S", "UD-IQ2_XXS")
    none = P.ckpt.three_bit(model_id, _ck_of(model_id, cid), ram).get("skip") == "none"
    return _ck_of(model_id, cid) in ONE_SETTING and not small and not none


def leans_more(model_id, ram, cid=None) -> bool:
    """does Standard lean more than usual towards loaded experts?  (1214's 3-bit file: ckpt.THREE_BIT)"""
    return float(P.ckpt.three_bit(model_id, _ck_of(model_id, cid), ram).get("bias", 0)) > 0.1


def leans_for_ram(model_id, ram, cid=None) -> bool:
    """does Standard lean a little more here because the PC has 64 GB?  (ckpt.iq2_bias_64)"""
    return bool(P.ckpt.iq2_bias_64(model_id, _ck_of(model_id, cid), ram))


def modes_of(model_id, cid=None, ram=None, saved=None) -> dict:
    """the choices the page shows for this model; `saved` = the saved choice (chosen_mode)"""
    if _ck_of(model_id, cid) not in ONE_SETTING:
        return MODES
    return {**MODES_ONE, "balanced": "no skip"} if saved == "balanced" and skips_light(model_id, ram, cid) else MODES_ONE


def mode_notes(model_id, ram, cid=None, saved=None) -> dict:
    """{mode: "89.9% agreement, 35 tok/s"} for this model (of checkpoint `cid`: else by its name, else the active
    one) at this PC's RAM, as measured on that checkpoint ("" where it was not)"""
    q = _quant(model_id)
    table = MEASURED_BY_CK.get(_ck_of(model_id, cid), {})
    out = {}
    for mode in modes_of(model_id, cid, ram, saved):
        cell = None
        if q and ram is not None and (table.get(q) or {}).get(mode):
            cell = table[q][mode][0 if ram >= 170 else 1 if ram >= 110 else 2 if ram >= 80 else 3]
        parts = []
        if cell and cell[0] is not None:
            parts.append(f"{cell[0]:.1f}% agreement")
        if cell and cell[1] is not None:
            parts.append(f"{cell[1]:.0f} tok/s")
        out[mode] = ", ".join(parts)
    return out


def default_mode(model_id, ram, cid=None) -> str:
    """the switch's position when the user never set it: Standard where there is one setting; else Quality for a 1-bit file under LOW_RAM_GB, else Fast
    (ds41_local.route_bias_choice does the same at start)"""
    if _ck_of(model_id, cid) in ONE_SETTING:
        return "auto"
    q = _quant(model_id)
    return "balanced" if ram is not None and ram < P.LOW_RAM_GB and q in ("UD-IQ1_M", "UD-IQ1_S") else "fast"


def chosen_mode(s: dict):
    """the user's own choice on the switch, or None (then default_mode applies)"""
    m = s.get("mode")
    return m if m in ("balanced", "exact") or (m == "fast" and s.get("mode_chosen")) else None
CUSTOM = "custom"                                              # the folder inside the model folder
RESTART_EXIT = 75                                              # serve_ds41.py's exit code: Start DeepSeek.bat starts it again


def load_settings() -> dict:
    try:
        with open(SETTINGS, encoding="utf-8-sig") as f:
            s = json.load(f)
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(s: dict) -> None:
    tmp = SETTINGS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1)
    os.replace(tmp, SETTINGS)


def check_gguf(path: str):
    """(True, "") when the engine can load this GGUF as the model, else (False, why, in plain words)."""
    if os.path.basename(path).find("-of-") >= 0 and "-00001-of-" not in os.path.basename(path):
        return False, "this is not the first file of a split model (pick the one named -00001-of-)"
    try:
        meta, _ = gguf_head.read_header(path)
    except (OSError, ValueError, KeyError, UnicodeError, MemoryError) as e:
        return False, f"it cannot be read as a GGUF file ({e})"
    if meta.get("general.architecture") != "deepseek41":
        return False, f"it is a {str(meta.get('general.architecture') or 'different')[:60]} model, not DeepSeek-V4.1-Flash"
    gone = P.ckpt.shards_missing(path)
    if gone:
        return False, f"it is only partly there: {len(gone)} of its files are missing ({gone[0]}{', ...' if len(gone) > 1 else ''})"
    experts = meta.get("deepseek41.expert_count", meta.get("deepseek41.n_routed_experts"))
    if experts is not None and experts != 384:
        return False, f"it has {str(experts)[:20]} experts per layer; this engine runs the full 384 (pruned models are not supported)"
    return True, ""


def check_exl3(path: str):
    """An EXL3 folder: exllamav3's own format, on the default GGUF's dense layers."""
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            c = json.load(f)
    except (OSError, ValueError, RecursionError):
        return False, "it has no readable config.json"
    if not isinstance(c, dict):
        return False, "its config.json is not a model's"
    if "quantization_config" not in c and "quantization" not in c:
        return False, "its config.json names no EXL3 quantization"
    return True, ""


def custom_models(m: str) -> list:
    """Everything in <models>/custom: [{id, name, ok, why, needs_default}].  id = what goes in model-choice.txt."""
    d = os.path.join(m, CUSTOM)
    out = []
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return out
    for n in names:
        p = os.path.join(d, n)
        if os.path.isdir(p):
            if not os.path.exists(os.path.join(p, "config.json")):
                continue
            ok, why = check_exl3(p)
            out.append({"id": f"{CUSTOM}/{n}", "name": n, "ok": ok, "why": why, "needs_default": True})
        elif n.lower().endswith(".gguf") and ("-of-" not in n or "-00001-of-" in n):
            ok, why = check_gguf(p)
            out.append({"id": f"{CUSTOM}/{n}", "name": n, "ok": ok, "why": why, "needs_default": "-00001-of-" not in n})
    return out


def _speed(tps: str, ram) -> str:
    """the writing speed column for this PC's RAM ('40 / 36 / 27 / 20' at 192 / 128 / 96 / 64 GB)"""
    cols = [x.strip() for x in tps.split("/")]
    if len(cols) != 4 or ram is None:
        return ""
    v = cols[0 if ram >= 170 else 1 if ram >= 110 else 2 if ram >= 80 else 3]
    return "" if v == "-" else f"{v} tok/s"


def recommended(ram, cid=None) -> str:
    """the name pick_model recommends for this RAM and checkpoint (the default one when None)"""
    return P.pick_for(ram, cid or P.DEFAULT_ID)


def catalog(m=None) -> dict:
    """The model list for the page: installed ones can be picked, the others are shown with what they take.  Every
    checkpoint's models (pick_model.menu_cks: 1214 and 1017), each row with its own checkpoint's numbers; picking
    another checkpoint's file switches the launcher to that checkpoint (model-choice.txt drives it)."""
    m = m or P.models_dir()
    ram = P.ram_gb()
    cks = P.menu_cks()
    multi = len(cks) > 1
    ids = [c["id"] for c in cks]
    rec_ck = P.DEFAULT_ID if P.DEFAULT_ID in ids else P.CK["id"]
    rec = recommended(ram, rec_ck)
    bases = {c["id"]: P.base_of(m, c) for c in cks}
    base = bases.get(P.CK["id"])
    any_base = base or next((b for b in bases.values() if b), None)
    cur = P.current()
    now = cur if cur and os.path.exists(cur if os.path.isabs(cur) else os.path.join(m, cur)) else base
    rows, seen = [], set()
    saved = chosen_mode(load_settings())

    def add(id_, name, gb, tps, agr, installed, is_rec=False, needs_default=False, cid=None, has_base=None):
        if id_ in seen:
            return
        seen.add(id_)
        has_base = base if has_base is None else has_base
        # agreement: 1017's column is with DeepSeek's API; 1214's numbers were measured another way (with its own model's
        # answers), so the card shows none for it rather than two measures side by side
        rows.append({"id": id_, "name": name, "gb": gb, "speed": _speed(tps, ram), "agreement": agr if agr != "-" and (cid or P.CK["id"]) == "1017" else "",
                     "installed": installed, "current": bool(id_) and id_ == now, "recommended": is_rec,
                     "checkpoint": cid or P.CK["id"],
                     "modes": mode_notes(id_ or name, ram, cid, saved), "skips": skips_light(id_ or name, ram, cid), "leans": leans_more(id_ or name, ram, cid), "leans_ram": leans_for_ram(id_ or name, ram, cid), "default_mode": default_mode(id_ or name, ram, cid),
                     "blocked": "needs the ds4 Q2 GGUF installed" if needs_default and not has_base else ""})

    for c in cks:
        cid, b = c["id"], bases[c["id"]]
        t = f" [{cid}]" if multi else ""
        # the ds4 Q2 GGUF: installed, or (not installed) offered for the active checkpoint when it has one (1214 has none)
        if b or (cid == P.CK["id"] and c["q2"]):
            add(b or "", P.DEFAULT[0] + t, P.DEFAULT[1], P.DEFAULT[2], P.DEFAULT[3], bool(b),
                cid == rec_ck and rec == "default", cid=cid, has_base=b)
        for q, (gb, tps, agr, eng) in c["unsloth_q"].items():
            p = P.unsloth_there(m, q, cid)
            if p or agr != "-" and P.offered(q, cid, ram):        # the unmeasured files stay on Choose Model.bat's list
                add(p or (q if cid == P.CK["id"] else f"{cid}/{q}"), "Unsloth " + q + P.quant_tag(q, cid) + t, gb, tps, agr,
                    bool(p), cid == rec_ck and rec == q, eng == "the default's", cid=cid, has_base=b)
        for f, (name, gb, tps, agr, _) in c["gsq"].items():
            if os.path.exists(os.path.join(m, f)):
                add(f, name + t, gb, tps, agr, True, False, True, cid=cid, has_base=b)
        for d, (name, gb, tps, agr, _) in c["exl3"].items():
            p = P.exl3_ready(m, d)
            if p:
                add(p, name + t, gb, tps, agr, True, False, True, cid=cid, has_base=b)
    custom = custom_models(m)
    for c in custom:
        if c["ok"]:
            rows.append({"id": c["id"], "name": c["name"] + " (your own)", "gb": None, "speed": "", "agreement": "", "installed": True,
                         "current": c["id"] == now, "recommended": False,
                         "modes": {k: "" for k in modes_of(c["id"], None, ram, saved)}, "skips": skips_light(c["id"], ram), "default_mode": default_mode(c["id"], ram),
                         "blocked": "needs the ds4 Q2 GGUF installed" if c["needs_default"] and not any_base else ""})
    s = load_settings()
    gpus = list_gpus()
    card = engine_card(gpus)
    return {"card_note": P.card_note((card or {}).get("mib")), "version": update_check.version(), "ram_gb": ram, "models": rows, "refused": [c for c in custom if not c["ok"]], "custom_folder": os.path.join(m, CUSTOM),
            "mode": chosen_mode(s), "gpus": gpus, "multi_gpu": bool(s.get("multi_gpu")),
            "helper_gpu": helper_gpu(gpus), "multi_gpu_note": multi_gpu_note(ram, card), "bias_override": "DS41_ROUTE_BIAS" in os.environ, "health": pc_health(),
            "repeat_text": repeat_text_state(s, ram),
            "phone": phone_state(s), "auto_pause_mib": int(s.get("auto_pause_mib") or 0), "web_search": web_state(s)}


# ---- use from other devices (a phone): the page's switch.  On: ds41_local.py writes "host": "0.0.0.0" and the API key
# into this PC's config (the server refuses to listen beyond this PC without a key); the page shows the address and the
# key as a QR code.  The Windows firewall rule is offered separately and only runs with Windows' own UAC prompt.
LOCAL_CONFIG = os.path.join(HERE, "local", "ds41-windows.json")
AUTO_PAUSE_CHOICES = (0, 512, 1024, 2048, 4096)

# ---- web search for Claude Code's WebSearch / Codex's web_search (the page's choice; serve/websearch.py runs it).
# ds41_local.py turns the choice into the config's "web_tools" block; a "web_tools" block of the config's own wins.
# The page never gets a saved key back, only whether there is one.
WEB_SEARCH = ("off", "keenable", "brave", "tavily", "searxng")
WEB_NEEDS_KEY = ("brave", "tavily")              # keenable: optional (without one, 1,000 searches an hour per IP)
CONFIG_TEMPLATE = os.path.join(HERE, "ds41-windows.json")


def web_state(s=None) -> dict:
    s = load_settings() if s is None else s
    w = s.get("web_search") if isinstance(s.get("web_search"), dict) else {}
    keys = w.get("keys") if isinstance(w.get("keys"), dict) else {}
    try:
        with open(CONFIG_TEMPLATE, encoding="utf-8-sig") as f:
            block = json.load(f).get("web_tools")
    except (OSError, ValueError, AttributeError):
        block = None
    own = bool(block)
    search = w.get("search") if w.get("search") in WEB_SEARCH else "off"
    # the config's own block is what runs (ds41_local.page_web): the page shows that one, not the saved choice
    own_search = str((block.get("search") if isinstance(block, dict) else "") or "off") if own else None
    return {"search": search, "fetch": bool(w.get("fetch")),
            "has_key": {b: bool(keys.get(b)) for b in ("keenable", *WEB_NEEDS_KEY)},
            "searxng_url": str(w.get("searxng_url") or ""), "own_config": own, "own_search": own_search}


def _web_apply(s: dict, req) -> dict:
    """the page's {"search", "key", "clear_key", "url", "fetch"}: checked, then the block to save (a blank key keeps
    the saved one; each service keeps its own key, so switching back needs none)"""
    if not isinstance(req, dict) or req.get("search") not in WEB_SEARCH:
        raise ValueError(f"web search must be one of {', '.join(WEB_SEARCH)}")
    w = dict(s.get("web_search")) if isinstance(s.get("web_search"), dict) else {}
    keys = dict(w.get("keys")) if isinstance(w.get("keys"), dict) else {}
    b = req["search"]
    key = str(req.get("key") or "").strip()
    if req.get("clear_key"):                     # forget first: a key typed in the same Save replaces it
        keys.pop(b, None)
    if key and b in ("keenable", *WEB_NEEDS_KEY):
        if len(key) > 500 or any(c.isspace() or c == '"' for c in key):
            raise ValueError("that API key does not look right (no spaces or quotes, at most 500 characters)")
        keys[b] = key
    if b in WEB_NEEDS_KEY and not keys.get(b):
        raise ValueError(f"{b.capitalize()} needs an API key")
    if b == "searxng":
        url = str(req.get("url") or w.get("searxng_url") or "").strip()
        if not url.startswith(("http://", "https://")) or len(url) > 500 or any(c.isspace() for c in url):
            raise ValueError("SearXNG needs its address, starting with http:// or https://")
        w["searxng_url"] = url
    w.update({"search": b, "fetch": bool(req.get("fetch")), "keys": keys})
    return w


def port() -> int:
    p = os.environ.get("DS41_PORT", "").strip()
    return int(p) if p.isdigit() else 8080


def lan_ips() -> list:
    """this PC's IPv4 addresses on its networks, the default route's first (sends nothing)"""
    import socket
    first, ips = None, set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sk:
            sk.connect(("10.255.255.255", 1))
            first = sk.getsockname()[0]
    except OSError:
        pass
    try:
        ips = {i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
    except OSError:
        pass
    ok = lambda ip: ip and not ip.startswith(("127.", "169.254.", "0."))   # noqa: E731
    return ([first] if ok(first) else []) + sorted(ip for ip in ips if ok(ip) and ip != first)


def rule_name(p=None) -> str:
    return f"Delta DeepSeek {p or port()}"


def firewall_rule(p=None):
    """True / False: the inbound rule for the port is there (read only, no admin); None: cannot tell (not Windows)"""
    if os.name != "nt":
        return None
    try:
        r = subprocess.run(["netsh", "advfirewall", "firewall", "show", "rule", f"name={rule_name(p)}"],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15,
                           errors="replace")   # Windows' own language, in the console's code page: not always readable
        return r.returncode == 0 and rule_name(p) in r.stdout
    except (OSError, subprocess.SubprocessError):
        return None


def firewall_command(add=True, p=None) -> str:
    """the PowerShell line the page shows (and runs elevated, after Windows' UAC prompt, when the user asks)"""
    p = p or port()
    if add:
        return (f'New-NetFirewallRule -DisplayName "{rule_name(p)}" -Direction Inbound -Protocol TCP -LocalPort {p} '
                f'-Action Allow -Profile Private')
    return f'Remove-NetFirewallRule -DisplayName "{rule_name(p)}"'


def change_firewall(add=True) -> bool:
    """run firewall_command elevated: Windows shows its UAC prompt and the user says yes or no there.  Never silent.
    -> whether the rule is there afterwards"""
    if os.name != "nt":
        raise ValueError("the firewall rule is for Windows")
    cmd = firewall_command(add).replace("'", "''")
    try:
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                        f"Start-Process powershell -Verb RunAs -Wait -WindowStyle Hidden -ArgumentList "
                        f"'-NoProfile','-Command','{cmd}'"], capture_output=True, timeout=180)
    except (OSError, subprocess.SubprocessError):
        pass
    return bool(firewall_rule())


def _local_config() -> dict:
    try:
        with open(LOCAL_CONFIG, encoding="utf-8-sig") as f:
            c = json.load(f)
        return c if isinstance(c, dict) else {}
    except (OSError, ValueError):
        return {}


def phone_state(s=None) -> dict:
    """for the page: is this server reachable from other devices now, at which addresses, with which key"""
    s = load_settings() if s is None else s
    c = _local_config()
    host = str(c.get("host") or "127.0.0.1")
    key = c.get("api_key")
    key = key[0] if isinstance(key, list) and key else key.split(",")[0].strip() if isinstance(key, str) else ""
    on = host not in ("127.0.0.1", "localhost", "::1", "")
    p = port()
    return {"on": on, "wanted": bool(s.get("phone")), "own_config": on and not s.get("phone"), "port": p,
            "addresses": lan_ips() if on else [], "key": key if on else "", "firewall": firewall_rule(p) if on else None,
            "firewall_add": firewall_command(True, p), "firewall_remove": firewall_command(False, p)}


def pc_health():
    """what windows_tips.py found at this start (local/windows-health.json): [{"text", "how"}], [] = all fine, None =
    not checked (DS41_NO_TIPS, another launcher)"""
    try:
        with open(os.path.join(HERE, "local", "windows-health.json"), encoding="utf-8") as f:
            items = json.load(f).get("items")
        return [x for x in items if isinstance(x, dict) and x.get("text")] if isinstance(items, list) else None
    except (OSError, ValueError, AttributeError):
        return None


def list_gpus() -> list:
    """[{index, name, mib, display, cc, lanes}] from nvidia-smi, in PCI bus order (cc: compute capability as 8.6, lanes:
    the PCIe link's current width; None when not read); [] without it"""
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap,pcie.link.width.current,display_active",
                            "--format=csv,noheader,nounits"],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10, errors="replace").stdout
    except (OSError, subprocess.SubprocessError):
        return []
    out = []
    for line in o.splitlines():
        a = [x.strip() for x in line.split(",")]
        if len(a) >= 3 and a[0].isdigit() and a[2].isdigit():
            cc = lanes = None
            if len(a) >= 6:
                try:
                    cc = float(a[3])
                except ValueError:
                    pass
                lanes = int(a[4]) if a[4].isdigit() else None
            out.append({"index": int(a[0]), "name": a[1], "mib": int(a[2]), "display": a[-1].lower() == "enabled",
                        "cc": cc, "lanes": lanes})
    return out


def engine_card(gpus, engine_gpu=None):
    """the card the engine runs on (a row of list_gpus()): DS41_GPU, else the one with the most VRAM; None if unknown"""
    if engine_gpu is None:
        g = os.environ.get("DS41_GPU", "").strip()
        engine_gpu = int(g) if g.isdigit() else (max(gpus, key=lambda x: x["mib"])["index"] if gpus else 0)
    return next((x for x in gpus if x["index"] == engine_gpu), None)


def multi_gpu_note(ram, card) -> str:
    """What the multi-GPU switch turns off on a PC with this much RAM and this engine card (engine_card()), for the Setup
    card: the rows of ds41_local.MEASURED, and pin_live() and long_prompt_batch() with the same limits as there."""
    mib, off = (card or {}).get("mib", 0), []
    gb24 = mib >= 24000
    if ram and (110 <= ram < 170 and mib >= 20000 or (60 <= ram < 110 or 170 <= ram < 200) and gb24):
        off.append("locked RAM that follows the chat (STRATA_PIN_LIVE)")
    if ram and ram >= 170 and gb24:
        off.append("wider batches for long prompts")
    also = f", and here with {'' if 110 <= ram < 170 else '1214 '}UD-IQ2_XXS " + " and ".join(off) if off else ""
    return (f"Turning it on switches off the speed-ups of 1.0 that were measured with one card only{also}. "
            "Which of the two is faster has not been measured.")


def helper_gpu(gpus, engine_gpu=None):
    """the second card for the helper: the largest one that is not the engine's, 8 GB or more, RTX 20 or newer (compute
    7.5: the CUDA 13 builds - the engine zips, PyTorch cu130 for pictures - have no code for older cards), a card without
    a display before one with, then the wider PCIe link (two 3060s here: x1 and x4; Windows reports display_active
    Disabled for the card driving the screen too, so the link is what tells them apart); None if there is none"""
    if engine_gpu is None:
        g = os.environ.get("DS41_GPU", "").strip()
        engine_gpu = int(g) if g.isdigit() else (max(gpus, key=lambda x: x["mib"])["index"] if gpus else 0)
    rest = [x for x in gpus if x["index"] != engine_gpu and x["mib"] >= 7800 and (x.get("cc") or 7.5) >= 7.5]
    return max(rest, key=lambda x: (x["mib"], not x.get("display"), x.get("lanes") or 0)) if rest else None


REPEAT_TEXT = ("auto", "on", "off")


def repeat_text_state(s, ram) -> dict:
    """The setting "Many questions about the same text" (ds41_local.REPEAT_TEXT): the saved choice, whether automatic means on with this much
    RAM and one card, whether on takes experts out of RAM here, whether it was measured, and a variable of the user's that wins"""
    c = s.get("repeat_text")
    out = {"choice": c if c in REPEAT_TEXT else "auto", "auto_on": False, "costs": False, "measured": True, "override": ""}
    try:
        import ds41_local as L
    except (Exception, SystemExit):   # noqa: BLE001  (a broken checkpoint table: the page still opens)
        return out
    if ram is not None:
        low, high = L.RAM_CLASSES["64"]
        out.update(auto_on=L.repeat_text_auto(ram), costs=low <= ram < high, measured=ram >= low)
    if os.environ.get("DS41_REPEAT_TEXT", "").strip():
        out["override"] = "DS41_REPEAT_TEXT"
    else:
        out["override"] = next((k for k in L.REPEAT_TEXT if os.environ.get(k, "").strip()), "")
    return out


def apply(req: dict) -> dict:
    """What the page's Apply sends: {model, mode, multi_gpu, repeat_text}.  Checks everything first, writes only if all is right."""
    m = P.models_dir()
    cat = catalog(m)
    s = load_settings()
    model = req.get("model")
    if model is not None:
        row = next((r for r in cat["models"] if r["id"] == model), None)
        if row is None or not row["installed"]:
            raise ValueError("that model is not installed")
        if row["blocked"]:
            raise ValueError(f"{row['name']} {row['blocked']}")
    mode = req.get("mode")
    if mode is not None and mode not in MODES and mode != "auto":
        raise ValueError("mode must be auto, fast, balanced or exact")
    if req.get("multi_gpu") and not cat["helper_gpu"]:
        raise ValueError("no second NVIDIA card (RTX 20 or newer, 8 GB or more) was found")
    if "repeat_text" in req and req["repeat_text"] not in REPEAT_TEXT:
        raise ValueError("repeat_text must be auto, on or off")
    if "auto_pause_mib" in req and req["auto_pause_mib"] not in AUTO_PAUSE_CHOICES:
        raise ValueError(f"auto_pause_mib must be one of {', '.join(map(str, AUTO_PAUSE_CHOICES))}")
    web = _web_apply(s, req["web_search"]) if "web_search" in req else None
    if model is not None:
        was = P.current()
        s["pending"] = {"model": was or ""}
    if mode == "auto":               # Standard: the launcher picks again, as if nothing had been chosen
        s.pop("mode", None)
        s.pop("mode_chosen", None)
    elif mode is not None:
        s["mode"] = mode
        s["mode_chosen"] = True      # from now on Fast means Fast, also where this PC's default is Quality
    if "multi_gpu" in req:
        s["multi_gpu"] = bool(req["multi_gpu"])
    if req.get("repeat_text") == "auto":     # never saved, like Standard
        s.pop("repeat_text", None)
    elif "repeat_text" in req:
        s["repeat_text"] = req["repeat_text"]
    if "phone" in req:
        s["phone"] = bool(req["phone"])
        if s["phone"] and not s.get("phone_key"):
            import secrets
            s["phone_key"] = secrets.token_urlsafe(24)       # 32 characters; kept for the next time it is switched on
    if "auto_pause_mib" in req:
        s["auto_pause_mib"] = int(req["auto_pause_mib"])
    if web is not None:
        s["web_search"] = web
    save_settings(s)
    if model is not None:            # last: when it cannot be written (a full drive), the model stays what it was
        P.write_choice(model)
    return s


def needs_restart(req: dict) -> bool:
    """an Apply that changes how the server starts (model, mode, cards, many questions about one text, phone access, web search); auto-pause applies
    at once"""
    return any(k in req for k in ("model", "mode", "multi_gpu", "repeat_text", "phone", "web_search"))


def started() -> None:
    """The model is loaded: the choice stays, whatever a later start does."""
    s = load_settings()
    if s.pop("pending", None) is not None:
        save_settings(s)


def rollback() -> bool:
    """After a start that failed: the model before the page's last change, once.  False = nothing to put back."""
    s = load_settings()
    p = s.pop("pending", None)
    if p is None:
        return False
    if not isinstance(p, dict):     # a hand-edited delta-settings.json: nothing to put back, but it starts
        save_settings(s)
        return False
    if p.get("model"):
        P.write_choice(p["model"])
    elif os.path.exists(P.CHOICE):
        os.remove(P.CHOICE)
    save_settings(s)
    return True


if __name__ == "__main__":
    if sys.argv[1:] == ["--rollback"]:
        ok = rollback()
        if ok:
            print("That model did not start: going back to the one that did.")
        sys.exit(0 if ok else 1)
    print(json.dumps(catalog(), indent=1))
