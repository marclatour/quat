# quat

Practical quaternary electronic CIM prototyping toolkit.

## Includes

- Quaternary types and conversion helpers
- QuatBridge boundary logic (symbol windows + snap behavior)
- QuatStore promoter/terminator model (`32`-quat promoter, `4`-quat terminator)
- Crossbar MVM simulation with quaternary conductance levels
- End-to-end recurrence demo (`operon -> compute -> operon`)
- Pure Python `unittest` suite

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python3 -m unittest discover -s tests -p "test_*.py" -v
python3 quat_breath_recurrence.py
```

## Spec

- `docs/quatstore_promoter_v0_1.md`
