from contextlib import closing
from datetime import datetime, timezone
from functools import wraps
from io import BytesIO
import json
import os
from pathlib import Path
import secrets
import sqlite3
import threading
import urllib.error
from urllib.parse import urlparse
import urllib.request

import click
from flask import (
    Flask,
    flash,
    g,
    jsonify,
    make_response,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from PIL import Image, UnidentifiedImageError
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

try:
    import psycopg
    from psycopg.rows import dict_row

    HAS_PSYCOPG = True
except ImportError:
    psycopg = None
    dict_row = None
    HAS_PSYCOPG = False

try:
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    HAS_LOCAL_TORCH = True
except ImportError:
    torch = None
    AutoImageProcessor = None
    AutoModelForImageClassification = None
    HAS_LOCAL_TORCH = False

try:
    from nudenet import NudeDetector
    import numpy as np

    HAS_NUDENET = True
except ImportError:
    NudeDetector = None
    np = None
    HAS_NUDENET = False

BASE_DIR = Path(__file__).resolve().parent
IS_VERCEL = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))
STORAGE_DIR = Path("/tmp") if IS_VERCEL else BASE_DIR
DB_PATH = STORAGE_DIR / "moderation.db"
SECRET_KEY_PATH = STORAGE_DIR / ".flask_secret"

MODEL_ID = "Falconsai/nsfw_image_detection"
LOCAL_MODEL_DIR = BASE_DIR / "models" / "nsfw_image_detection"
HF_ROUTER_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_ID}"


class ModerationServiceError(Exception):
    """Raised when remote inference configuration or upstream service fails."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def get_database_url() -> str:
    """Return configured Postgres URL from Vercel/standard environment variables if present."""
    raw = (
        os.environ.get("DATABASE_URL")
        or os.environ.get("POSTGRES_URL")
        or os.environ.get("POSTGRES_PRISMA_URL")
        or ""
    ).strip()
    if raw.startswith("postgres://"):
        raw = raw.replace("postgres://", "postgresql://", 1)
    return raw


def use_postgres() -> bool:
    """Return True when a Postgres connection string and psycopg driver are available."""
    return bool(get_database_url() and HAS_PSYCOPG)


def adapt_sql(query: str) -> str:
    """Convert SQLite '?' placeholders to PostgreSQL '%s' placeholders when using Postgres."""
    if use_postgres():
        return query.replace("?", "%s")
    return query


def load_or_create_secret_key() -> str:
    """Load secret key from env or local generated key file without hardcoding secrets."""
    env_key = os.environ.get("FLASK_SECRET_KEY")
    if env_key:
        return env_key
    if SECRET_KEY_PATH.is_file():
        existing = SECRET_KEY_PATH.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    generated = secrets.token_hex(32)
    SECRET_KEY_PATH.write_text(generated, encoding="utf-8")
    return generated


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB max upload size
app.config["SECRET_KEY"] = load_or_create_secret_key()
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "gif"}
VALID_DECISIONS = {"Approved", "Flagged", "Manual Review"}

# Conservative thresholds: borderline images are routed to Manual Review.
APPROVED_MIN_NORMAL_CONFIDENCE = 0.85
FLAGGED_MIN_NSFW_CONFIDENCE = 0.70

_db_lock = threading.Lock()
_db_initialized_target = None

_model_lock = threading.Lock()
_processor = None
_model = None
_nudenet_detector = None

NUDENET_EXPLICIT_CLASSES = {
    "FEMALE_GENITALIA_EXPOSED",
    "MALE_GENITALIA_EXPOSED",
    "FEMALE_BREAST_EXPOSED",
    "BUTTOCKS_EXPOSED",
    "ANUS_EXPOSED",
}
NUDENET_REVIEW_CLASSES = {
    "FEMALE_BREAST_COVERED",
    "FEMALE_GENITALIA_COVERED",
    "BUTTOCKS_COVERED",
    "ANUS_COVERED",
    "MALE_BREAST_EXPOSED",
    "BELLY_EXPOSED",
}


def open_raw_db_connection():
    """Open a new SQLite or PostgreSQL connection depending on environment configuration."""
    db_url = get_database_url()
    if db_url and HAS_PSYCOPG:
        return psycopg.connect(db_url, row_factory=dict_row)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def get_db():
    """Return a per-request database connection."""
    if "db" not in g:
        g.db = open_raw_db_connection()
    return g.db


@app.teardown_appcontext
def close_db(_exception=None):
    """Close the per-request database connection if opened."""
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def db_fetch_one(query: str, params: tuple = ()):
    """Execute a SELECT query and return one row as a dict or None."""
    conn = get_db()
    with closing(conn.cursor()) as cur:
        cur.execute(adapt_sql(query), params)
        row = cur.fetchone()
    return dict(row) if row is not None else None


def db_fetch_all(query: str, params: tuple = ()) -> list[dict]:
    """Execute a SELECT query and return all rows as a list of dicts."""
    conn = get_db()
    with closing(conn.cursor()) as cur:
        cur.execute(adapt_sql(query), params)
        rows = cur.fetchall()
    return [dict(row) for row in rows]


def init_db(force: bool = False):
    """Create moderation_logs and admins tables in PostgreSQL or SQLite if missing."""
    global _db_initialized_target
    target = get_database_url() if use_postgres() else str(DB_PATH)
    if not force and _db_initialized_target == target:
        return

    with _db_lock:
        if not force and _db_initialized_target == target:
            return
        id_col = "SERIAL PRIMARY KEY" if use_postgres() else "INTEGER PRIMARY KEY AUTOINCREMENT"
        with closing(open_raw_db_connection()) as conn:
            with conn:
                with closing(conn.cursor()) as cur:
                    cur.execute(
                        f"""
                        CREATE TABLE IF NOT EXISTS moderation_logs (
                            id {id_col},
                            filename TEXT NOT NULL,
                            image_format TEXT NOT NULL,
                            width INTEGER NOT NULL,
                            height INTEGER NOT NULL,
                            size_bytes INTEGER NOT NULL,
                            decision TEXT NOT NULL,
                            label TEXT NOT NULL,
                            confidence REAL NOT NULL,
                            normal_score REAL NOT NULL,
                            nsfw_score REAL NOT NULL,
                            engine TEXT NOT NULL,
                            created_at TEXT NOT NULL
                        )
                        """
                    )
                    cur.execute(
                        f"""
                        CREATE TABLE IF NOT EXISTS admins (
                            id {id_col},
                            username TEXT NOT NULL UNIQUE,
                            password_hash TEXT NOT NULL,
                            created_at TEXT NOT NULL
                        )
                        """
                    )
        _db_initialized_target = target


def create_admin_account(
    username: str, password: str, only_if_empty: bool = False
) -> None:
    """Create a hashed admin account without storing plaintext passwords."""
    clean_username = username.strip()
    if len(clean_username) < 3:
        raise ValueError("Username must be at least 3 characters long.")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")

    init_db()
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    password_hash = generate_password_hash(password)

    with closing(open_raw_db_connection()) as conn:
        if use_postgres():
            with conn.transaction():
                with closing(conn.cursor()) as cur:
                    cur.execute("LOCK TABLE admins IN EXCLUSIVE MODE")
                    if only_if_empty:
                        cur.execute("SELECT COUNT(*) AS cnt FROM admins")
                        if cur.fetchone()["cnt"] > 0:
                            raise PermissionError(
                                "An admin account already exists. Public registration is disabled."
                            )
                    cur.execute(
                        "SELECT id FROM admins WHERE username = %s", (clean_username,)
                    )
                    if cur.fetchone() is not None:
                        raise ValueError(f"Admin username '{clean_username}' already exists.")
                    cur.execute(
                        "INSERT INTO admins (username, password_hash, created_at) VALUES (%s, %s, %s)",
                        (clean_username, password_hash, created_at),
                    )
        else:
            conn.isolation_level = None
            conn.execute("BEGIN IMMEDIATE")
            try:
                if only_if_empty:
                    count = conn.execute("SELECT COUNT(*) FROM admins").fetchone()[0]
                    if count > 0:
                        raise PermissionError(
                            "An admin account already exists. Public registration is disabled."
                        )
                existing = conn.execute(
                    "SELECT id FROM admins WHERE username = ?", (clean_username,)
                ).fetchone()
                if existing is not None:
                    raise ValueError(f"Admin username '{clean_username}' already exists.")
                conn.execute(
                    "INSERT INTO admins (username, password_hash, created_at) VALUES (?, ?, ?)",
                    (clean_username, password_hash, created_at),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise


def has_admin_accounts() -> bool:
    """Return True if at least one admin account exists."""
    return db_fetch_one("SELECT 1 AS present FROM admins LIMIT 1") is not None


def get_current_admin():
    """Return the authenticated admin row if the session is valid, else None."""
    admin_id = session.get("admin_id")
    if not admin_id:
        return None
    row = db_fetch_one(
        "SELECT id, username, created_at FROM admins WHERE id = ?", (admin_id,)
    )
    if row is None:
        session.clear()
        return None
    return row


def is_safe_next_url(target: str | None) -> bool:
    """Allow only local relative redirect paths to prevent open redirects."""
    if not target:
        return False
    parsed = urlparse(target)
    return not parsed.scheme and not parsed.netloc and target.startswith("/") and not target.startswith("//")


def admin_required(view_func):
    """Protect admin HTML routes and API endpoints from unauthenticated access."""

    @wraps(view_func)
    def wrapped_view(*args, **kwargs):
        init_db()
        admin = get_current_admin()
        if admin is None:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required."}), 401
            flash("Please sign in with an admin account to access that page.", "warning")
            return redirect(url_for("login", next=request.path))

        response = make_response(view_func(*args, **kwargs))
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
        return response

    return wrapped_view


@app.context_processor
def inject_auth_context():
    """Expose authenticated admin metadata and storage status to all templates."""
    try:
        init_db()
        current_admin = get_current_admin()
    except Exception:
        current_admin = None
    return {
        "current_admin": current_admin,
        "ephemeral_storage": IS_VERCEL and not use_postgres(),
    }


def record_moderation_result(file_meta: dict, moderation: dict, engine: str) -> tuple[int, str]:
    """Insert a privacy-safe moderation record (no raw image bytes) into the database."""
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    db = get_db()
    params = (
        file_meta["filename"],
        file_meta["format"],
        file_meta["width"],
        file_meta["height"],
        file_meta["size_bytes"],
        moderation["decision"],
        moderation["label"],
        moderation["confidence"],
        moderation["scores"]["normal"],
        moderation["scores"]["nsfw"],
        engine,
        created_at,
    )
    if use_postgres():
        with closing(db.cursor()) as cur:
            cur.execute(
                """
                INSERT INTO moderation_logs (
                    filename, image_format, width, height, size_bytes,
                    decision, label, confidence, normal_score, nsfw_score,
                    engine, created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                params,
            )
            record_id = int(cur.fetchone()["id"])
        db.commit()
        return record_id, created_at

    cursor = db.execute(
        """
        INSERT INTO moderation_logs (
            filename, image_format, width, height, size_bytes,
            decision, label, confidence, normal_score, nsfw_score,
            engine, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        params,
    )
    db.commit()
    return cursor.lastrowid, created_at


def get_dashboard_data() -> dict:
    """Fetch real aggregate counts and recent moderation activity from the database."""
    counts_row = db_fetch_one(
        """
        SELECT
            COUNT(*) AS total,
            COALESCE(SUM(CASE WHEN decision = 'Approved' THEN 1 ELSE 0 END), 0) AS approved,
            COALESCE(SUM(CASE WHEN decision = 'Flagged' THEN 1 ELSE 0 END), 0) AS flagged,
            COALESCE(SUM(CASE WHEN decision = 'Manual Review' THEN 1 ELSE 0 END), 0) AS manual_review
        FROM moderation_logs
        """
    ) or {"total": 0, "approved": 0, "flagged": 0, "manual_review": 0}

    recent_rows = db_fetch_all(
        """
        SELECT
            id, filename, image_format, width, height, size_bytes,
            decision, label, confidence, normal_score, nsfw_score,
            engine, created_at
        FROM moderation_logs
        ORDER BY id DESC
        LIMIT 8
        """
    )

    return {
        "stats": {
            "total": int(counts_row["total"]),
            "approved": int(counts_row["approved"]),
            "flagged": int(counts_row["flagged"]),
            "manual_review": int(counts_row["manual_review"]),
        },
        "recent_activity": recent_rows,
    }


def get_moderation_history(decision_filter: str | None = None, limit: int = 100) -> list[dict]:
    """Fetch moderation history rows from the database, optionally filtered by decision."""
    if decision_filter in VALID_DECISIONS:
        return db_fetch_all(
            """
            SELECT
                id, filename, image_format, width, height, size_bytes,
                decision, label, confidence, normal_score, nsfw_score,
                engine, created_at
            FROM moderation_logs
            WHERE decision = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (decision_filter, limit),
        )
    return db_fetch_all(
        """
        SELECT
            id, filename, image_format, width, height, size_bytes,
            decision, label, confidence, normal_score, nsfw_score,
            engine, created_at
        FROM moderation_logs
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    )


def is_allowed_file(filename: str) -> bool:
    """Return True if the filename has a supported image extension."""
    suffix = Path(filename).suffix.lower().lstrip(".")
    return suffix in ALLOWED_EXTENSIONS


def get_moderation_model():
    """Lazily load and cache the local CPU image moderation model."""
    global _processor, _model
    if _processor is not None and _model is not None:
        return _processor, _model

    with _model_lock:
        if _processor is None or _model is None:
            use_local = LOCAL_MODEL_DIR.is_dir()
            source = str(LOCAL_MODEL_DIR) if use_local else MODEL_ID
            _processor = AutoImageProcessor.from_pretrained(
                source, local_files_only=use_local
            )
            _model = AutoModelForImageClassification.from_pretrained(
                source, local_files_only=use_local
            )
            _model.to("cpu")
            _model.eval()
    return _processor, _model


def decide_moderation(normal_score: float, nsfw_score: float) -> str:
    """Map model probabilities to Approved, Flagged, or Manual Review conservatively."""
    if nsfw_score >= FLAGGED_MIN_NSFW_CONFIDENCE:
        return "Flagged"
    if normal_score >= APPROVED_MIN_NORMAL_CONFIDENCE:
        return "Approved"
    return "Manual Review"


def build_moderation_result(normal_score: float, nsfw_score: float) -> dict:
    """Format class probabilities and conservative decision consistently."""
    if nsfw_score > normal_score:
        predicted_label = "nsfw"
        confidence = nsfw_score
    else:
        predicted_label = "normal"
        confidence = normal_score

    return {
        "decision": decide_moderation(normal_score, nsfw_score),
        "label": predicted_label,
        "confidence": round(confidence, 4),
        "scores": {
            "normal": round(normal_score, 4),
            "nsfw": round(nsfw_score, 4),
        },
        "thresholds": {
            "approved_min_normal": APPROVED_MIN_NORMAL_CONFIDENCE,
            "flagged_min_nsfw": FLAGGED_MIN_NSFW_CONFIDENCE,
        },
    }


def run_local_moderation(image: Image.Image) -> dict:
    """Run local CPU inference with Falconsai/nsfw_image_detection on an in-memory image."""
    processor, model = get_moderation_model()
    rgb_image = image.convert("RGB")
    inputs = processor(images=rgb_image, return_tensors="pt")

    with torch.no_grad():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)[0]

    scores = {}
    for idx, prob in enumerate(probabilities):
        raw_label = model.config.id2label.get(idx, str(idx)).lower()
        scores[raw_label] = float(prob.item())

    return build_moderation_result(scores.get("normal", 0.0), scores.get("nsfw", 0.0))


def get_nudenet_detector():
    """Lazily load and cache the lightweight NudeNet 320n ONNX detector."""
    global _nudenet_detector
    if _nudenet_detector is not None:
        return _nudenet_detector

    with _model_lock:
        if _nudenet_detector is None:
            _nudenet_detector = NudeDetector()
    return _nudenet_detector


def run_nudenet_moderation(image: Image.Image) -> dict:
    """Run in-process ONNX moderation via NudeNet without external APIs."""
    detector = get_nudenet_detector()
    rgb_image = image.convert("RGB")
    buf = BytesIO()
    rgb_image.save(buf, format="JPEG", quality=92)
    try:
        detections = detector.detect(buf.getvalue())
    except TypeError:
        bgr_array = np.array(rgb_image)[:, :, ::-1]
        detections = detector.detect(bgr_array)

    max_explicit = max(
        (
            float(d.get("score", 0.0))
            for d in detections
            if d.get("class") in NUDENET_EXPLICIT_CLASSES
        ),
        default=0.0,
    )
    max_review = max(
        (
            float(d.get("score", 0.0))
            for d in detections
            if d.get("class") in NUDENET_REVIEW_CLASSES
        ),
        default=0.0,
    )

    if max_explicit >= 0.60:
        nsfw_score = min(1.0, max(0.70, max_explicit))
    elif max_explicit >= 0.25 or max_review >= 0.45:
        nsfw_score = min(0.69, max(0.35, max_explicit, max_review * 0.6))
    else:
        nsfw_score = min(0.10, max(max_explicit, max_review * 0.2))

    normal_score = max(0.0, 1.0 - nsfw_score)
    return build_moderation_result(normal_score, nsfw_score)


def run_hf_inference_api(image: Image.Image) -> dict:
    """Run moderation via Hugging Face Inference Router when local engines are unavailable."""
    hf_token = (os.environ.get("HF_TOKEN") or "").strip()
    if not hf_token:
        raise ModerationServiceError(
            "HF_TOKEN environment variable is not configured.",
            status_code=503,
        )

    buf = BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=92)
    req = urllib.request.Request(
        HF_ROUTER_URL,
        data=buf.getvalue(),
        headers={
            "Authorization": f"Bearer {hf_token}",
            "Content-Type": "image/jpeg",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            raise ModerationServiceError(
                "The Hugging Face model is warming up. Please click Check Image again in a few seconds.",
                status_code=503,
            ) from exc
        raise ModerationServiceError(
            f"Hugging Face Inference API returned HTTP {exc.code}.",
            status_code=502,
        ) from exc
    except urllib.error.URLError as exc:
        raise ModerationServiceError(
            "Unable to reach Hugging Face Inference API.",
            status_code=502,
        ) from exc

    if not isinstance(payload, list):
        raise ModerationServiceError(
            "Unexpected response format from Hugging Face Inference API.",
            status_code=502,
        )

    scores = {}
    for item in payload:
        if isinstance(item, dict) and "label" in item and "score" in item:
            scores[str(item["label"]).lower()] = float(item["score"])

    if "normal" not in scores and "nsfw" not in scores:
        raise ModerationServiceError(
            "Hugging Face Inference API did not return normal/nsfw classification scores.",
            status_code=502,
        )

    return build_moderation_result(scores.get("normal", 0.0), scores.get("nsfw", 0.0))


def moderate_image(image: Image.Image) -> tuple[dict, str]:
    """Use local PyTorch locally, NudeNet ONNX on Vercel, or HF API as final fallback."""
    if HAS_LOCAL_TORCH and not IS_VERCEL:
        return run_local_moderation(image), f"Local AI Moderation ({MODEL_ID})"
    if HAS_NUDENET:
        return run_nudenet_moderation(image), "Local ONNX AI Moderation (NudeNet 320n)"
    return run_hf_inference_api(image), f"Hugging Face Inference API ({MODEL_ID})"


@app.route("/")
def home():
    """Render the image upload and moderation interface."""
    return render_template("index.html", active_page="upload")


@app.route("/setup", methods=["GET", "POST"])
def setup_first_admin():
    """Allow creating only the very first admin account; lock permanently afterward."""
    init_db()
    if has_admin_accounts():
        if request.method == "POST":
            return (
                render_template(
                    "login.html",
                    active_page="login",
                    error_message=(
                        "Setup is locked: an admin account already exists. "
                        "Additional registrations through the website are disabled."
                    ),
                    has_admins=True,
                    next_url="",
                ),
                403,
            )
        flash("Admin setup is already complete. Please sign in.", "warning")
        return redirect(url_for("login"))

    error_message = None
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        confirm_password = request.form.get("confirm_password") or ""

        if password != confirm_password:
            error_message = "Passwords do not match."
        else:
            try:
                create_admin_account(username, password, only_if_empty=True)
                flash(
                    "First admin account created securely. Please sign in below.",
                    "info",
                )
                return redirect(url_for("login"))
            except PermissionError:
                return (
                    render_template(
                        "login.html",
                        active_page="login",
                        error_message=(
                            "Setup is locked: an admin account already exists. "
                            "Additional registrations through the website are disabled."
                        ),
                        has_admins=True,
                        next_url="",
                    ),
                    403,
                )
            except ValueError as exc:
                error_message = str(exc)

    return render_template(
        "setup.html",
        active_page="login",
        error_message=error_message,
    )


@app.route("/login", methods=["GET", "POST"])
def login():
    """Authenticate an admin user using hashed passwords stored in the database."""
    init_db()
    if get_current_admin() is not None:
        return redirect(url_for("dashboard"))

    next_url = request.args.get("next") or request.form.get("next")
    error_message = None

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""

        if not username or not password:
            error_message = "Please enter both username and password."
        else:
            admin = db_fetch_one(
                "SELECT id, username, password_hash FROM admins WHERE username = ?",
                (username,),
            )
            if admin is None or not check_password_hash(admin["password_hash"], password):
                error_message = "Invalid username or password."
            else:
                session.clear()
                session["admin_id"] = admin["id"]
                session["admin_username"] = admin["username"]
                if is_safe_next_url(next_url):
                    return redirect(next_url)
                return redirect(url_for("dashboard"))

    return render_template(
        "login.html",
        active_page="login",
        error_message=error_message,
        has_admins=has_admin_accounts(),
        next_url=next_url if is_safe_next_url(next_url) else "",
    )


@app.route("/logout", methods=["POST"])
def logout():
    """Clear the admin session and redirect to the login page."""
    session.clear()
    flash("You have been logged out securely.", "info")
    return redirect(url_for("login"))


@app.route("/dashboard")
@admin_required
def dashboard():
    """Render the protected Admin Dashboard populated directly from the database."""
    data = get_dashboard_data()
    return render_template(
        "dashboard.html",
        active_page="dashboard",
        stats=data["stats"],
        recent_activity=data["recent_activity"],
    )


@app.route("/history")
@admin_required
def history():
    """Render the protected Moderation History log from the database."""
    selected_decision = request.args.get("decision", "All")
    decision_filter = selected_decision if selected_decision in VALID_DECISIONS else None
    records = get_moderation_history(decision_filter=decision_filter)
    return render_template(
        "history.html",
        active_page="history",
        records=records,
        selected_decision=decision_filter or "All",
    )


@app.route("/api/stats")
@admin_required
def api_stats():
    """Return real-time moderation statistics and recent activity as JSON."""
    return jsonify(get_dashboard_data())


@app.route("/upload", methods=["POST"])
def upload_image():
    """Validate an uploaded image in memory, run moderation, and log metadata."""
    init_db()

    if "image" not in request.files:
        return jsonify({"error": "No image file was provided."}), 400

    file = request.files["image"]
    if not file or not file.filename:
        return jsonify({"error": "Please select an image file before checking."}), 400

    safe_name = secure_filename(file.filename)
    if not safe_name or not is_allowed_file(safe_name):
        return (
            jsonify(
                {
                    "error": (
                        "Unsupported file type. Please upload a PNG, JPG, JPEG, WEBP, or GIF image."
                    )
                }
            ),
            400,
        )

    image_bytes = file.read()
    if not image_bytes:
        return jsonify({"error": "The uploaded file is empty."}), 400

    try:
        with Image.open(BytesIO(image_bytes)) as img:
            img.verify()
        with Image.open(BytesIO(image_bytes)) as img:
            width, height = img.size
            image_format = img.format or Path(safe_name).suffix.lstrip(".").upper()
            moderation, engine = moderate_image(img)
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "The selected file could not be read as a valid image."}), 400
    except ModerationServiceError as exc:
        return jsonify({"error": exc.message}), exc.status_code
    except Exception:
        return (
            jsonify(
                {
                    "error": (
                        "AI image moderation could not process this image. Please try again."
                    )
                }
            ),
            500,
        )

    file_meta = {
        "filename": safe_name,
        "format": image_format,
        "width": width,
        "height": height,
        "size_bytes": len(image_bytes),
    }

    try:
        record_id, created_at = record_moderation_result(file_meta, moderation, engine)
    except Exception:
        return (
            jsonify({"error": "Failed to store moderation result in the database."}),
            500,
        )

    return jsonify(
        {
            "status": "moderated",
            "engine": engine,
            "aws_connected": False,
            "message": f"Analyzed using {engine}. AWS Rekognition is not connected.",
            "record_id": record_id,
            "created_at": created_at,
            "moderation": moderation,
            "file": file_meta,
        }
    )


@app.errorhandler(413)
def file_too_large(_error):
    """Return a JSON error when the uploaded image exceeds the size limit."""
    return jsonify({"error": "Image exceeds the 10 MB upload limit."}), 413


@app.cli.command("create-admin")
@click.option("--username", prompt=True, help="Admin username (min 3 characters).")
@click.option(
    "--password",
    prompt=True,
    hide_input=True,
    confirmation_prompt=True,
    help="Admin password (min 8 characters).",
)
def create_admin_cli(username: str, password: str):
    """Create an admin account securely from the command line."""
    try:
        create_admin_account(username, password)
        click.echo(f"Admin account '{username.strip()}' created successfully.")
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


init_db()

if __name__ == "__main__":
    app.run(debug=True)
