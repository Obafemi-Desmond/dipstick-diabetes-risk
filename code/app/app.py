"""Diabetes risk prediction web application (Chapter 3, Sections 3.6 and 3.7).

Run from the repository root:
    python code/app/app.py
then open http://127.0.0.1:5000

On first start the app creates code/app/instance/app.db, registers code/models/model_v1.joblib
as the active model and writes a random administrator password to
code/app/instance/admin_credentials.txt. Keep that file private; it is excluded from git.
"""
import os
import secrets
import shutil
import sqlite3
import sys
import time
from datetime import datetime
from functools import wraps
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import (Flask, abort, flash, g, jsonify, redirect, render_template, request, session,
                   url_for)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dipstick_model import (DIPSTICK_LABELS, FEATURE_LABELS, FULL_FEATURES,  # noqa: E402
                            make_explainer, risk_band)

SCHEMA = """
CREATE TABLE IF NOT EXISTS admin_user (
    admin_id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_version (
    model_id INTEGER PRIMARY KEY AUTOINCREMENT,
    admin_id INTEGER REFERENCES admin_user(admin_id),
    file_name TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    cv_auc_roc REAL,
    uploaded_at TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS prediction_log (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER REFERENCES model_version(model_id),
    requested_at TEXT NOT NULL,
    risk_band TEXT NOT NULL,
    response_time_ms REAL NOT NULL
);
"""

TEST_TYPES = {"fasting": 1.0, "random": 0.0}
SEXES = {"F": 0.0, "M": 1.0}
AGE_MIN, AGE_MAX = 18, 110
REQUIRED_KEYS = {"pipeline", "features", "threshold", "high_cut", "background", "algorithm"}


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def create_app(instance_dir=None, initial_model=None, admin_password=None):
    app = Flask(__name__, instance_path=str(instance_dir or HERE / "instance"))
    inst = Path(app.instance_path)
    (inst / "models").mkdir(parents=True, exist_ok=True)
    key_file = inst / "secret_key"
    if not key_file.exists():
        key_file.write_text(secrets.token_hex(32))
    app.config.update(SECRET_KEY=key_file.read_text().strip(), DATABASE=str(inst / "app.db"),
                      MODEL_DIR=str(inst / "models"), MAX_CONTENT_LENGTH=20 * 1024 * 1024)
    app.model_cache = {}

    # ---------------- database ----------------
    def get_db():
        if "db" not in g:
            g.db = sqlite3.connect(app.config["DATABASE"])
            g.db.row_factory = sqlite3.Row
        return g.db

    @app.teardown_appcontext
    def close_db(_exc):
        db = g.pop("db", None)
        if db is not None:
            db.close()

    with app.app_context():
        db = get_db()
        db.executescript(SCHEMA)
        if db.execute("SELECT COUNT(*) FROM admin_user").fetchone()[0] == 0:
            pw = admin_password or secrets.token_urlsafe(9)
            db.execute("INSERT INTO admin_user (username, password_hash, created_at) VALUES (?,?,?)",
                       ("admin", generate_password_hash(pw), now()))
            if admin_password is None:
                (inst / "admin_credentials.txt").write_text(
                    f"username: admin\npassword: {pw}\n(created {now()}; keep this file private)\n")
        if db.execute("SELECT COUNT(*) FROM model_version").fetchone()[0] == 0:
            src = Path(initial_model or HERE.parent / "models" / "model_v1.joblib")
            bundle = joblib.load(src)
            shutil.copy(src, inst / "models" / src.name)
            db.execute("INSERT INTO model_version (admin_id, file_name, algorithm, cv_auc_roc, uploaded_at,"
                       " is_active) VALUES (1,?,?,?,?,1)",
                       (src.name, bundle["algorithm"], bundle.get("cv_auc"), now()))
        db.commit()

    # ---------------- model loading (hot-swappable) ----------------
    def active_model():
        row = get_db().execute("SELECT * FROM model_version WHERE is_active=1").fetchone()
        if row is None:
            abort(503)
        mid = row["model_id"]
        if mid not in app.model_cache:
            bundle = joblib.load(Path(app.config["MODEL_DIR"]) / row["file_name"])
            bundle["explainer"] = make_explainer(bundle["pipeline"], bundle["features"], bundle["background"])
            app.model_cache.clear()  # keep only the model in use
            app.model_cache[mid] = bundle
        return mid, app.model_cache[mid]

    # ---------------- validation and prediction ----------------
    def validate(form):
        errors, x = [], {}
        raw_age = (form.get("age") or "").strip()
        try:
            age = float(raw_age)
            if not raw_age or age != int(age) or not AGE_MIN <= age <= AGE_MAX:
                raise ValueError
            x["age"] = age
        except ValueError:
            errors.append(f"Age must be a whole number of years between {AGE_MIN} and {AGE_MAX}.")
        if form.get("sex") not in SEXES:
            errors.append("Please select the patient's sex.")
        else:
            x["male"] = SEXES[form["sex"]]
        if form.get("test_type") not in TEST_TYPES:
            errors.append("Please select the type of glucose test requested.")
        else:
            x["fasting"] = TEST_TYPES[form["test_type"]]
        for field, label in (("urine_glucose", "urine glucose"), ("urine_ketone", "urine ketones")):
            v = form.get(field, "")
            if v not in {str(i) for i in range(6)}:
                errors.append(f"Please select the {label} reading.")
            else:
                x[field] = float(v)
        return errors, x

    def predict(x):
        t0 = time.perf_counter()
        mid, b = active_model()
        row = pd.DataFrame([[x[f] for f in b["features"]]], columns=b["features"])
        prob = float(b["pipeline"].predict_proba(row)[0, 1])
        band = risk_band(prob, b["threshold"], b["high_cut"])
        sv = b["explainer"](row.to_numpy(dtype=float)).values[0]
        contrib = sorted(({"feature": f, "label": FEATURE_LABELS.get(f, f), "value": float(v)}
                          for f, v in zip(b["features"], sv)), key=lambda c: -abs(c["value"]))
        ms = (time.perf_counter() - t0) * 1000
        db = get_db()
        db.execute("INSERT INTO prediction_log (model_id, requested_at, risk_band, response_time_ms)"
                   " VALUES (?,?,?,?)", (mid, now(), band, ms))
        db.commit()
        return {"risk_score": prob, "risk_band": band, "contributions": contrib, "model_id": mid,
                "algorithm": b["algorithm"], "threshold": b["threshold"], "high_cut": b["high_cut"],
                "response_time_ms": ms}

    # ---------------- health worker pages ----------------
    @app.route("/")
    def index():
        return render_template("index.html", dipstick=DIPSTICK_LABELS, form={}, errors=[])

    @app.route("/predict", methods=["POST"])
    def predict_page():
        errors, x = validate(request.form)
        if errors:
            return render_template("index.html", dipstick=DIPSTICK_LABELS, form=request.form,
                                   errors=errors), 400
        res = predict(x)
        maxabs = max(abs(c["value"]) for c in res["contributions"]) or 1
        return render_template("result.html", r=res, maxabs=maxabs)

    @app.route("/api/predict", methods=["POST"])
    def predict_api():
        errors, x = validate(request.get_json(force=True, silent=True) or {})
        if errors:
            return jsonify({"errors": errors}), 400
        return jsonify(predict(x))

    # ---------------- administrator area ----------------
    def login_required(view):
        @wraps(view)
        def wrapped(*a, **kw):
            if "admin_id" not in session:
                return redirect(url_for("admin_login", next=request.path))
            return view(*a, **kw)
        return wrapped

    def check_csrf():
        if request.form.get("csrf") != session.get("csrf"):
            abort(400)

    @app.route("/admin/login", methods=["GET", "POST"])
    def admin_login():
        error = None
        if request.method == "POST":
            row = get_db().execute("SELECT * FROM admin_user WHERE username=?",
                                   (request.form.get("username", ""),)).fetchone()
            if row and check_password_hash(row["password_hash"], request.form.get("password", "")):
                session.clear()
                session["admin_id"] = row["admin_id"]
                session["csrf"] = secrets.token_hex(16)
                return redirect(url_for("admin"))
            error = "Incorrect username or password."
        return render_template("admin_login.html", error=error), (401 if error else 200)

    @app.route("/admin/logout", methods=["POST"])
    def admin_logout():
        session.clear()
        return redirect(url_for("index"))

    @app.route("/admin")
    @login_required
    def admin():
        db = get_db()
        models = db.execute("SELECT m.*, COUNT(p.log_id) AS n FROM model_version m LEFT JOIN prediction_log p"
                            " ON p.model_id=m.model_id GROUP BY m.model_id ORDER BY m.model_id DESC").fetchall()
        total = db.execute("SELECT COUNT(*) FROM prediction_log").fetchone()[0]
        bands = {r["risk_band"]: r["n"] for r in db.execute(
            "SELECT risk_band, COUNT(*) AS n FROM prediction_log GROUP BY risk_band")}
        days = db.execute("SELECT substr(requested_at,1,10) AS day, COUNT(*) AS n,"
                          " AVG(response_time_ms) AS ms FROM prediction_log GROUP BY day"
                          " ORDER BY day DESC LIMIT 14").fetchall()
        return render_template("admin.html", models=models, total=total, bands=bands, days=days,
                               csrf=session["csrf"])

    @app.route("/admin/upload", methods=["POST"])
    @login_required
    def admin_upload():
        check_csrf()
        f = request.files.get("model_file")
        if not f or not f.filename.endswith(".joblib"):
            flash("Please choose a .joblib model file.", "error")
            return redirect(url_for("admin"))
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"{stamp}_{secure_filename(f.filename)}"
        path = Path(app.config["MODEL_DIR"]) / name
        f.save(path)
        try:  # only administrators can upload, since loading a model file runs its code
            b = joblib.load(path)
            missing = REQUIRED_KEYS - set(b)
            if missing:
                raise ValueError("missing " + ", ".join(sorted(missing)))
            if list(b["features"]) != FULL_FEATURES:
                raise ValueError("the model must use the five inputs of the input form")
            p = b["pipeline"].predict_proba(b["background"][b["features"]].head(5))[:, 1]
            if not np.all((p >= 0) & (p <= 1)):
                raise ValueError("the model returned invalid risk scores")
        except Exception as e:  # noqa: BLE001
            path.unlink(missing_ok=True)
            flash(f"Model rejected: {e}.", "error")
            return redirect(url_for("admin"))
        db = get_db()
        db.execute("UPDATE model_version SET is_active=0")
        db.execute("INSERT INTO model_version (admin_id, file_name, algorithm, cv_auc_roc, uploaded_at, is_active)"
                   " VALUES (?,?,?,?,?,1)", (session["admin_id"], name, b["algorithm"], b.get("cv_auc"), now()))
        db.commit()
        flash(f"Model {f.filename} uploaded and now in use.", "ok")
        return redirect(url_for("admin"))

    @app.route("/admin/activate/<int:model_id>", methods=["POST"])
    @login_required
    def admin_activate(model_id):
        check_csrf()
        db = get_db()
        if db.execute("SELECT 1 FROM model_version WHERE model_id=?", (model_id,)).fetchone() is None:
            abort(404)
        db.execute("UPDATE model_version SET is_active = (model_id = ?)", (model_id,))
        db.commit()
        flash(f"Model {model_id} is now in use.", "ok")
        return redirect(url_for("admin"))

    @app.template_filter("pct")
    def pct(v):
        return f"{100 * v:.0f}"

    return app


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    create_app(instance_dir=os.environ.get("INSTANCE_DIR")).run(host="127.0.0.1", port=port, debug=False)
