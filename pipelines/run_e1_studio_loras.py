#!/usr/bin/env python3
"""E1: Studio H3 + realism/physics/continuity LoRA matrix, 5 x 5s I2V renders.

Resumable: state in $BENCH_DIR/e1_state.json (default ./bench2026).
Serial queue only (POST /api/jobs); never bypasses the queue.
Usage: run_e1_studio_loras.py            (run all, skip already-done entries)
       run_e1_studio_loras.py retry <key> (clear one entry to re-run it)
"""
import ast, json, os, sys, time, urllib.request

API = os.environ.get("STUDIO_API_URL", "http://127.0.0.1:7870")
T8 = os.environ.get("COMFY_API_URL", "http://127.0.0.1:8188")
NOTE_DIR = os.environ.get("BENCH_DIR", "./bench2026")
MANIFEST = os.path.join(NOTE_DIR, "manifest.json")
STATE = os.path.join(NOTE_DIR, "e1_state.json")
RENDER_ROOT = os.environ.get("STUDIO_RENDER_ROOT", os.path.expanduser("~/ImaginationStudio"))

ANIME = {"id": "anime-slider", "strength": -2.0}

# key -> (shot code, quality, loras)
PLAN = [
    ("e1-S1-fh20-lora", "S1", "fh20",
     [{"id": "realism-people", "strength": 0.7},
      {"id": "natural-face-speech", "strength": 0.7}, ANIME]),
    ("e1-S1-fh8-lora", "S1", "fh8",
     [{"id": "realism-people", "strength": 0.7},
      {"id": "natural-face-speech", "strength": 0.7}, ANIME]),
    ("e1-S2-fh20-lora", "S2", "fh20",
     [{"id": "spatial-physics", "strength": 0.4}, ANIME]),
    ("e1-S3-fh20-lora", "S3", "fh20",
     [{"id": "spatial-physics", "strength": 0.4}, ANIME]),
    ("e1-S4-fh20-lora", "S4", "fh20",
     [{"id": "realism-people", "strength": 0.65},
      {"id": "motion-continuity-repair", "strength": 0.7}, ANIME]),
]


def api(path, body=None, method=None):
    url = API + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", "Origin": API})
    return json.load(urllib.request.urlopen(req))


def t8_free():
    req = urllib.request.Request(T8 + "/free", data=json.dumps(
        {"unload_models": True, "free_memory": True}).encode(), method="POST",
        headers={"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req))
    except Exception as e:
        return {"error": str(e)}


def jobs():
    d = api("/api/jobs")
    return d if isinstance(d, list) else d.get("jobs", [])


def queue_clear():
    return not any(j["status"] in ("queued", "running") for j in jobs())


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {"jobs": {}}


def save_state(st):
    tmp = STATE + ".tmp"
    json.dump(st, open(tmp, "w"), indent=1)
    os.replace(tmp, STATE)


def abs_out(rel):
    if not rel:
        return None
    if rel.startswith("/"):
        return rel
    return os.path.join(RENDER_ROOT, rel)


def likeness_of(j):
    shot = j.get("shot") or {}
    takes = shot.get("takes") or []
    if takes:
        first = takes[0].get("first") or {}
        return first.get("likeness")
    return None


def wait_for(job_id, label, timeout=5400):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            j = api("/api/jobs/" + job_id)
        except Exception:
            j = next((x for x in jobs() if x["id"] == job_id), None)
        if j and j.get("status") in ("done", "failed", "cancelled"):
            return j
        time.sleep(30)
    raise TimeoutError(label + " after " + str(timeout) + "s")


def main():
    manifest = json.load(open(MANIFEST))
    shots = {s["code"]: s for s in manifest["shots"]}
    st = load_state()

    if len(sys.argv) >= 3 and sys.argv[1] == "retry":
        key = sys.argv[2]
        st["jobs"].pop(key, None)
        save_state(st)
        print("retry: cleared", key, flush=True)

    # free T8 ComfyUI memory before starting
    print("[t8] freeing ComfyUI memory:", t8_free(), flush=True)
    time.sleep(5)
    mem = api("/api/memory")
    print("[mem] available_mb:", mem.get("available_mb"), "headroom_mb:", mem.get("headroom_mb"), flush=True)
    if (mem.get("available_mb") or 0) < 40000:
        print("[mem] WARNING: available memory low, continuing anyway", flush=True)

    for key, code, quality, loras in PLAN:
        shot = shots[code]
        entry = st["jobs"].get(key)
        if entry and entry.get("status") == "done":
            print("[skip] %s already done (%ss)" % (key, entry.get("elapsed_s")), flush=True)
            continue

        print("[submit] %s seed=%s quality=%s loras=%s" % (
            key, shot["seed"], quality, json.dumps(loras)), flush=True)
        while not queue_clear():
            print("  queue busy, waiting...", flush=True)
            time.sleep(20)

        params = {
            "prompt": shot["h3_prompt"],
            "image": shot["anchor_png_studio_rel"],
            "quality": quality,
            "preset": "native",
            "seconds": 5,
            "seed": shot["seed"],
            "loras": loras,
        }
        t_submit = time.time()
        try:
            r = api("/api/jobs", {"kind": "video", "title": key, "params": params})
        except urllib.error.HTTPError as e:
            err_body = e.read().decode(errors="replace")
            print("[submit FAIL] %s HTTP %s: %s" % (key, e.code, err_body), flush=True)
            st["jobs"][key] = {"job_id": None, "status": "submit_failed",
                               "elapsed_s": None, "outputs": None,
                               "shot_passed": None, "likeness": None,
                               "error": "HTTP %s: %s" % (e.code, err_body[:2000])}
            save_state(st)
            continue
        except Exception as e:
            print("[submit FAIL] %s: %s" % (key, e), flush=True)
            st["jobs"][key] = {"job_id": None, "status": "submit_failed",
                               "elapsed_s": None, "outputs": None,
                               "shot_passed": None, "likeness": None,
                               "error": str(e)}
            save_state(st)
            continue

        job_id = r.get("id") or r.get("job_id")
        print("  queued as", job_id, flush=True)
        st["jobs"][key] = {"job_id": job_id, "status": "running",
                           "elapsed_s": None, "outputs": None,
                           "shot_passed": None, "likeness": None, "error": None}
        save_state(st)

        try:
            j = wait_for(job_id, key)
        except TimeoutError as e:
            print("[timeout] %s" % e, flush=True)
            entry = st["jobs"].get(key) or {}
            entry.update({"status": "timeout", "error": str(e)})
            st["jobs"][key] = entry
            save_state(st)
            continue

        elapsed = j.get("elapsed") or (time.time() - t_submit)
        outs = j.get("outputs") or []
        shot_res = j.get("shot") or {}
        rec = {"job_id": job_id, "status": j.get("status"),
               "elapsed_s": round(elapsed), "elapsed_wall_s": round(time.time() - t_submit),
               "outputs": [abs_out(o) for o in outs],
               "shot_passed": shot_res.get("passed"),
               "likeness": likeness_of(j),
               "error": j.get("error")}
        st["jobs"][key] = rec
        save_state(st)
        print("[done] %s status=%s elapsed=%ss passed=%s likeness=%s out=%s error=%s" % (
            key, rec["status"], rec["elapsed_s"], rec["shot_passed"],
            rec["likeness"], rec["outputs"], rec["error"]), flush=True)

    # release Studio memory for the next phase (ComfyUI)
    try:
        rel = api("/api/memory/release", {}, method="POST")
    except Exception as e:
        rel = {"error": str(e)}
    print("[release]", rel, flush=True)
    time.sleep(5)
    mem = api("/api/memory")
    print("[mem after release] available_mb:", mem.get("available_mb"), flush=True)

    print("FINAL STATE:", json.dumps(st["jobs"], indent=1), flush=True)


if __name__ == "__main__":
    main()
