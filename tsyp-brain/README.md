# City Brain (standalone)

The TSYP14 City Brain, phase 2: connected to the Triplet C Twin and Guardian (github.com/anon3452/Triplet-C).
Alone, it runs on its built-in mocks (Triplet C Twin and Guardian stand-ins).

```
brain/          the Brain itself (see brain/README.md and brain/INTERFACE.md)
scenarios/      Test Book runner: python scenarios/run.py --all
TESTBOOK.md     the 24 scenarios (generated: python scenarios/make_testbook.py), and the phase-1 -> Triplet C mapping
logs/           one .jsonl + .txt per scenario run, and the service logs
secrets/        ca.crt + brain.password from the broker host (git-ignored, never commit)
.env            broker and Twin addresses (git-ignored; template .env.example)
start_brain.sh  orchestrator (:8500) + control center (:8765); --engines also starts the axis engines,
                --live uses the Triplet C Twin and Guardian (Kafka + MCP). Windows: brain\start_brain.bat --live
```

## Run

```bash
pip install -r brain/requirements.txt
./start_brain.sh                         # then open http://127.0.0.1:8765
python3 scenarios/run.py --all           # the 24 Test Book scenarios (EM03, EM04, TR01, TR02, PO02, PO03, CF01: mock only)
python3 -m pytest brain/tests brain/control_center/tests -q
```

## Notes

- The emergency engine's `.venv` was not copied. Recreate it if you use that engine.
- The transportation engine (`--engines`) needs SUMO. The triplet used the Twin's bundled copy, so here you need
  SUMO installed (`sumo` on the PATH or `SUMO_HOME` set).
- Triplet C Twin: see "On the Triplet C Twin" in brain/README.md. Check the link first:
  `python brain/check_twin_link.py` (it ends with LINK CHECK PASSED or what to fix).
