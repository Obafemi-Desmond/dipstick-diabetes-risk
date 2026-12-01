"""System testing of the web application (Chapter 3, Section 3.11).

Run from the repository root:
    python code/test_app.py

Uses a separate instance folder (code/app/test_instance) so that test traffic
never reaches the real prediction log. Writes code/results/functional_tests.csv
and code/results/system_tests.json. Needs the study data and the files that
train_models.py writes from it, so it can only be run where the data are held.
"""
import io
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "app"))
from app import create_app  # noqa: E402
from dipstick_model import FULL_FEATURES, make_pipeline, prepare_paau  # noqa: E402

INST = CODE / "app" / "test_instance"
RES = CODE / "results"
PORT = 5051
BASE = f"http://127.0.0.1:{PORT}"


def post_json(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body, status = json.loads(r.read()), r.status
    except urllib.error.HTTPError as e:
        body, status = json.loads(e.read()), e.code
    return status, body, (time.perf_counter() - t0) * 1000


def row_payload(r):
    return {"age": str(int(r["age"])), "sex": "M" if r["male"] == 1 else "F",
            "test_type": "fasting" if r["fasting"] == 1 else "random",
            "urine_glucose": str(int(r["urine_glucose"])), "urine_ketone": str(int(r["urine_ketone"]))}


def main():
    if INST.exists():
        shutil.rmtree(INST)
    pw = os.urandom(9).hex()
    # create the instance (database, admin account, model 1) before the server starts
    app = create_app(instance_dir=INST, admin_password=pw)
    env = dict(os.environ, PORT=str(PORT), INSTANCE_DIR=str(INST), PYTHONPATH=str(CODE))
    server = subprocess.Popen([sys.executable, str(CODE / "app" / "app.py")], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(BASE + "/", timeout=1)
                break
            except Exception:
                time.sleep(0.2)
        results = {"environment": {"python": platform.python_version(), "os": platform.platform(),
                                   "cpu": platform.processor(), "server": "Flask development server"}}

        # ---------------- consistency and response time (live server) ----------------
        X = pd.read_csv(RES / "consistency_inputs.csv")
        ref = pd.read_csv(RES / "final_model_predictions.csv")["prob"].to_numpy()
        bundle = joblib.load(CODE / "models" / "model_v1.joblib")
        complete = X.dropna().index
        diffs, rt_client, rt_server, bands_ok = [], [], [], 0
        first = None
        for i in complete:
            status, body, ms = post_json("/api/predict", row_payload(X.loc[i]))
            assert status == 200, body
            if first is None:
                first = ms
                continue  # first request includes loading the model and explainer
            diffs.append(abs(body["risk_score"] - ref[i]))
            p = ref[i]
            exp_band = "High" if p >= bundle["high_cut"] else "Moderate" if p >= bundle["threshold"] else "Low"
            bands_ok += body["risk_band"] == exp_band
            rt_client.append(ms)
            rt_server.append(body["response_time_ms"])
        # the first record is checked too, now that the model is loaded
        i0 = complete[0]
        _, body, _ = post_json("/api/predict", row_payload(X.loc[i0]))
        diffs.append(abs(body["risk_score"] - ref[i0]))
        p = ref[i0]
        bands_ok += body["risk_band"] == ("High" if p >= bundle["high_cut"] else
                                          "Moderate" if p >= bundle["threshold"] else "Low")
        rc, rs = np.array(rt_client), np.array(rt_server)
        results["consistency"] = {
            "records_checked": int(len(diffs)), "records_skipped_missing_dipstick": int(len(X) - len(complete)),
            "max_abs_difference": float(max(diffs)), "identical_to_1e-9": int(sum(d < 1e-9 for d in diffs)),
            "band_agreement": int(bands_ok)}
        results["response_time_ms"] = {
            "first_request": first, "requests": int(len(rc)),
            "client_mean": rc.mean(), "client_median": float(np.median(rc)),
            "client_p95": float(np.percentile(rc, 95)), "client_max": rc.max(),
            "server_mean": rs.mean(), "server_p95": float(np.percentile(rs, 95)),
            "within_2s": int((rc < 2000).sum())}
        print(json.dumps(results, indent=1, default=float))

        # ---------------- functional tests ----------------
        c = app.test_client()
        valid = {"age": "55", "sex": "F", "test_type": "random", "urine_glucose": "3", "urine_ketone": "0"}
        cases = []

        def case(cid, desc, expected, ok, actual):
            cases.append({"id": cid, "test": desc, "expected": expected, "actual": actual,
                          "result": "Pass" if ok else "Fail"})

        r = c.get("/")
        case("FT01", "Open the input form", "Form with five inputs is shown",
             r.status_code == 200 and all(f'name="{f}"' in r.text for f in
                                          ["age", "sex", "test_type", "urine_glucose", "urine_ketone"]),
             f"HTTP {r.status_code}, five inputs present")
        r = c.post("/predict", data=valid)
        ok = r.status_code == 200 and "Risk score" in r.text and "Main contributing factors" in r.text \
            and "Confirm with a laboratory blood glucose test" in r.text
        case("FT02", "Submit valid details (55, female, random, glucose ++, ketones negative)",
             "Risk score, risk band, explanation and disclaimer shown", ok,
             f"HTTP {r.status_code}, all four elements shown")

        def rejected(cid, desc, data, msg):
            r = c.post("/predict", data=data)
            case(cid, desc, "Rejected with a clear message",
                 r.status_code == 400 and msg in r.text and "Risk score" not in r.text,
                 f"HTTP {r.status_code}, message shown, no prediction")

        rejected("FT03", "Age left blank", {**valid, "age": ""}, "Age must be a whole number")
        rejected("FT04", "Age of 150", {**valid, "age": "150"}, "Age must be a whole number")
        rejected("FT05", "Age of 12 (under 18)", {**valid, "age": "12"}, "Age must be a whole number")
        rejected("FT06", "Age typed as text (abc)", {**valid, "age": "abc"}, "Age must be a whole number")
        rejected("FT07", "Sex not selected", {**valid, "sex": ""}, "select the patient&#39;s sex")
        rejected("FT08", "Type of test not selected", {**valid, "test_type": ""}, "type of glucose test")
        rejected("FT09", "Urine glucose outside the dipstick scale (9)", {**valid, "urine_glucose": "9"},
                 "urine glucose reading")
        r = c.post("/predict", data={})
        case("FT10", "Submit an empty form", "All five problems listed", r.status_code == 400 and
             r.text.count("<li>") == 5, f"HTTP {r.status_code}, {r.text.count('<li>')} messages")
        status, body, _ = post_json("/api/predict", {"age": "150"})
        case("FT11", "Invalid request to the JSON interface", "HTTP 400 with error list",
             status == 400 and len(body.get("errors", [])) == 5, f"HTTP {status}, {len(body.get('errors', []))} errors")

        r = c.get("/admin")
        case("FT12", "Open the administrator area without logging in", "Redirected to login page",
             r.status_code == 302 and "/admin/login" in r.headers["Location"], f"HTTP {r.status_code} to login")
        r = c.post("/admin/login", data={"username": "admin", "password": "wrong-password"})
        case("FT13", "Log in with a wrong password", "Access refused",
             r.status_code == 401 and "Incorrect username or password" in r.text, f"HTTP {r.status_code}, refused")
        r = c.post("/admin/login", data={"username": "admin", "password": pw}, follow_redirects=True)
        case("FT14", "Log in with the correct password", "Dashboard shown",
             r.status_code == 200 and "Usage statistics" in r.text, f"HTTP {r.status_code}, dashboard shown")

        db = sqlite3.connect(INST / "app.db")
        n_before = db.execute("SELECT COUNT(*) FROM prediction_log").fetchone()[0]
        c.post("/predict", data=valid)
        r = c.get("/admin")
        n_after = db.execute("SELECT COUNT(*) FROM prediction_log").fetchone()[0]
        case("FT15", "Make one prediction and reload the dashboard", "Prediction count rises by one",
             n_after == n_before + 1 and f'<span class="num">{n_after}</span>' in r.text,
             f"{n_before} to {n_after}")
        cols = [row[1] for row in db.execute("PRAGMA table_info(prediction_log)")]
        case("FT16", "Inspect the prediction_log table", "No patient details stored",
             cols == ["log_id", "model_id", "requested_at", "risk_band", "response_time_ms"],
             "Columns " + ", ".join(cols))
        h = db.execute("SELECT password_hash FROM admin_user").fetchone()[0]
        case("FT17", "Inspect the stored administrator password", "Salted hash, not plain text",
             pw not in h and h.startswith(("scrypt:", "pbkdf2:")), h.split("$")[0] + " hash")

        with c.session_transaction() as s:
            csrf = s["csrf"]
        r = c.post("/admin/upload", data={"csrf": csrf, "model_file": (io.BytesIO(b"hello"), "notes.txt")},
                   content_type="multipart/form-data", follow_redirects=True)
        case("FT18", "Upload a file that is not a model (.txt)", "Rejected, model in use unchanged",
             "Please choose a .joblib model file" in r.text, "Rejected with message")
        r = c.post("/admin/upload", data={"csrf": csrf, "model_file": (io.BytesIO(b"not a model"), "broken.joblib")},
                   content_type="multipart/form-data", follow_redirects=True)
        active = db.execute("SELECT model_id FROM model_version WHERE is_active=1").fetchone()[0]
        case("FT19", "Upload a damaged .joblib file", "Rejected, model in use unchanged",
             "Model rejected" in r.text and active == 1, f"Rejected, model {active} still in use")
        r = c.post("/admin/upload", data={"model_file": (io.BytesIO(b"x"), "m.joblib")},
                   content_type="multipart/form-data")
        case("FT20", "Upload without the form's security token", "Request refused", r.status_code == 400,
             f"HTTP {r.status_code}")

        # a retrained model (Random Forest with fixed settings) to test replacement
        df = pd.read_csv(ROOT / "data" / "PAAU_study_data.csv")
        Xa, y = prepare_paau(df)
        pipe, _ = make_pipeline("Random Forest")
        pipe.set_params(model__n_estimators=100, model__max_depth=3, model__min_samples_leaf=5)
        pipe.fit(Xa[FULL_FEATURES], y)
        b2 = dict(bundle, pipeline=pipe, algorithm="Random Forest", cv_auc=None)
        buf = io.BytesIO()
        joblib.dump(b2, buf)
        buf.seek(0)
        r = c.post("/admin/upload", data={"csrf": csrf, "model_file": (buf, "model_v2_retrained.joblib")},
                   content_type="multipart/form-data", follow_redirects=True)
        status, body, _ = post_json("/api/predict", valid)  # live server, never restarted
        case("FT21", "Upload a valid retrained model while the server runs", "New model used at once, no restart",
             "now in use" in r.text and body.get("model_id") == 2 and body.get("algorithm") == "Random Forest",
             f"Live server answered with model {body.get('model_id')} ({body.get('algorithm')})")
        r = c.post("/admin/activate/1", data={"csrf": csrf}, follow_redirects=True)
        status, body, _ = post_json("/api/predict", valid)
        case("FT22", "Restore the earlier model", "Model 1 used again", body.get("model_id") == 1,
             f"Live server answered with model {body.get('model_id')}")
        c.post("/admin/logout")
        r = c.get("/admin")
        case("FT23", "Log out and reopen the administrator area", "Redirected to login page",
             r.status_code == 302, f"HTTP {r.status_code} to login")
        db.close()

        ft = pd.DataFrame(cases)
        ft.to_csv(RES / "functional_tests.csv", index=False)
        print(ft[["id", "result", "actual"]].to_string(index=False))
        results["functional"] = {"cases": len(ft), "passed": int((ft.result == "Pass").sum())}
        with open(RES / "system_tests.json", "w") as f:
            json.dump(results, f, indent=1, default=float)
        # keep the password for the screenshot step only, inside the test instance
        (INST / "admin_credentials.txt").write_text(f"username: admin\npassword: {pw}\n")
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
