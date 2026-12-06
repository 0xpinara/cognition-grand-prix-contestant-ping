"""Rewrite SafetyConfig field defaults in participants/ping_driver.py (candidate branches differ only here).

Usage: python tools/set_defaults.py TREE '{"understeer_k": 0.0015, "hazard_gating": true}'
Fails if a field is missing, so a typo cannot silently leave a default unchanged.
"""
import json
from pathlib import Path
import re
import sys


def main():
    tree, overrides = Path(sys.argv[1]), json.loads(sys.argv[2])
    path = tree / "participants" / "ping_driver.py"
    text = path.read_text()
    for key, value in overrides.items():
        literal = repr(value) if not isinstance(value, bool) else ("True" if value else "False")
        pattern = re.compile(rf"^(    {re.escape(key)}: [A-Za-z_]+ = )([^#\n]*?)([ \t]*#[^\n]*)?$", re.M)

        def sub(m):
            comment = m.group(3)
            if not comment:
                return f"{m.group(1)}{literal}"
            pad = max(1, len(m.group(2)) + len(comment) - len(comment.lstrip()) - len(literal))
            return f"{m.group(1)}{literal}{' ' * pad}{comment.lstrip()}"
        text, n = pattern.subn(sub, text)
        if n != 1:
            raise SystemExit(f"field {key!r}: {n} matches")
    path.write_text(text)
    sys.path.insert(0, str(tree))
    from participants.ping_driver import SafetyConfig
    cfg = SafetyConfig()
    bad = {k: getattr(cfg, k) for k, v in overrides.items() if getattr(cfg, k) != v}
    if bad:
        raise SystemExit(f"defaults not applied: {bad}")
    print(json.dumps({k: getattr(cfg, k) for k in overrides}))


if __name__ == "__main__":
    main()
