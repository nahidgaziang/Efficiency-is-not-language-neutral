import datetime, json, os, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
STATUS = os.path.join(ROOT, "EXPERIMENTS", "logs", "r5_safety_status.json")
GATE_LOG = os.path.join(ROOT, "EXPERIMENTS", "logs", "r5_gate.log")


def below_normal():
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def _log(msg):
    os.makedirs(os.path.dirname(GATE_LOG), exist_ok=True)
    with open(GATE_LOG, "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}\n")


def _status():
    try:
        with open(STATUS, encoding="utf-8") as fh:
            st = json.load(fh)
        return st if time.time() - float(st.get("epoch", 0)) <= 180 else None
    except Exception:
        return None


def _self_check():
    return False, []


def gate(name):
    waited = 0
    while True:
        st = _status()
        if st is not None:
            if not st.get("pause"):
                break
            if waited == 0:
                _log(f"{name}: waiting (supervisor: ac={st.get('ac')}, cooling_until={st.get('cooling_until')})")
            time.sleep(30)
            waited += 30
            continue
        hot, samples = _self_check()
        if not hot:
            break
        _log(f"{name}: supervisor status stale; own counters hot {samples}; waiting 300 s")
        time.sleep(300)
        waited += 300
    if waited:
        _log(f"{name}: resumed after {waited} s")
