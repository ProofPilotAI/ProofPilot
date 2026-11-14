
import os
import db_compat
sqlite3 = db_compat.sqlite3
import hashlib
import requests
from datetime import datetime, timedelta, timezone
import re
from flask import Flask, request, render_template_string, session, redirect, url_for
from functools import wraps
import secrets
from werkzeug.security import generate_password_hash, check_password_hash
from flask import send_file, send_from_directory
from io import BytesIO
from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader
from docx import Document
from openai import OpenAI
from markupsafe import Markup, escape
from webauthn import (
    generate_registration_options,
    verify_registration_response,
    generate_authentication_options,
    verify_authentication_response,
    options_to_json,
    base64url_to_bytes
)
from webauthn.helpers.structs import (
    AuthenticatorSelectionCriteria,
    AuthenticatorAttachment,
    ResidentKeyRequirement,
    UserVerificationRequirement,
    PublicKeyCredentialDescriptor
)
import base64
import json
from authlib.integrations.flask_client import OAuth
from joserfc import jwk, jwt


app = Flask(__name__)

def avatar_gradient(user_id):
    palettes = (
        "linear-gradient(135deg, #0ea5e9, #6366f1)",
        "linear-gradient(135deg, #8b5cf6, #ec4899)",
        "linear-gradient(135deg, #14b8a6, #0ea5e9)",
        "linear-gradient(135deg, #10b981, #06b6d4)",
    )
    try:
        index = int(user_id or 0) % len(palettes)
    except (TypeError, ValueError):
        index = 0
    return palettes[index]

app.jinja_env.globals["avatar_gradient"] = avatar_gradient

SECRET_KEY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".flask_secret_key")

if os.environ.get("FLASK_SECRET_KEY"):
    app.secret_key = os.environ["FLASK_SECRET_KEY"]
elif os.path.exists(SECRET_KEY_FILE):
    with open(SECRET_KEY_FILE, "r", encoding="utf-8") as key_file:
        app.secret_key = key_file.read().strip()
else:
    generated_secret = secrets.token_hex(32)
    with open(SECRET_KEY_FILE, "w", encoding="utf-8") as key_file:
        key_file.write(generated_secret)
    app.secret_key = generated_secret

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# OAuth / OpenID Connect clients
oauth = OAuth(app)

oauth.register(
    name="google",
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_id=os.environ.get("GOOGLE_CLIENT_ID"),
    client_secret=os.environ.get("GOOGLE_CLIENT_SECRET"),
    client_kwargs={"scope": "openid email profile"},
)

def create_apple_client_secret():
    team_id = os.environ.get("APPLE_TEAM_ID", "").strip()
    key_id = os.environ.get("APPLE_KEY_ID", "").strip()
    client_id = os.environ.get("APPLE_CLIENT_ID", "").strip()
    private_key = os.environ.get("APPLE_PRIVATE_KEY", "").replace("\\n", "\n")

    if not all((team_id, key_id, client_id, private_key)):
        return None

    signing_key = jwk.import_key(private_key, key_type="EC")
    now = int(datetime.now(timezone.utc).timestamp())

    return jwt.encode(
        {"alg": "ES256", "kid": key_id},
        {
            "iss": team_id,
            "iat": now,
            "exp": now + (180 * 24 * 60 * 60),
            "aud": "https://appleid.apple.com",
            "sub": client_id,
        },
        signing_key,
    )

try:
    apple_client_secret = create_apple_client_secret()
except Exception:
    app.logger.exception("Apple Sign in client-secret configuration failed.")
    apple_client_secret = None

oauth.register(
    name="apple",
    server_metadata_url="https://appleid.apple.com/.well-known/openid-configuration",
    client_id=os.environ.get("APPLE_CLIENT_ID"),
    client_secret=apple_client_secret,
    client_kwargs={"scope": "openid email"},
)


def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped_view



def extract_uploaded_documents(uploaded_files):
    """Extract text from supported documents without saving uploads to disk."""
    extracted = []
    total_files = 0
    max_file_size = 5 * 1024 * 1024

    for uploaded_file in uploaded_files:
        if not uploaded_file or not uploaded_file.filename:
            continue

        total_files += 1
        if total_files > 5:
            raise ValueError("You can attach a maximum of 5 documents.")

        filename = uploaded_file.filename
        extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

        if extension not in {"pdf", "docx", "txt"}:
            raise ValueError(
                f"{filename}: Unsupported document type. Use PDF, DOCX or TXT."
            )

        data = uploaded_file.read(max_file_size + 1)

        if len(data) > max_file_size:
            raise ValueError(f"{filename}: The maximum file size is 5 MB.")

        if not data:
            raise ValueError(f"{filename}: The file is empty.")

        try:
            if extension == "pdf":
                reader = PdfReader(BytesIO(data), strict=False)

                if reader.is_encrypted:
                    raise ValueError("Password-protected PDFs are not supported.")

                if len(reader.pages) > 30:
                    raise ValueError("PDF files are limited to 30 pages.")

                text = "\n".join(
                    page.extract_text() or "" for page in reader.pages
                )

            elif extension == "docx":
                document = Document(BytesIO(data))
                parts = [paragraph.text for paragraph in document.paragraphs]

                for table in document.tables:
                    for row in table.rows:
                        parts.append(" | ".join(cell.text for cell in row.cells))

                text = "\n".join(parts)

            else:
                try:
                    text = data.decode("utf-8-sig")
                except UnicodeDecodeError:
                    raise ValueError("The TXT file must use UTF-8 encoding.")

        except ValueError:
            raise
        except Exception:
            raise ValueError(f"{filename}: The document could not be read.")

        if text.strip():
            extracted.append(f"DOCUMENT: {filename}\n{text.strip()}")

    combined = "\n\n".join(extracted)
    return combined[:30000]



def extract_uploaded_images(uploaded_files):
    """Validate and encode supported images for multimodal AI analysis."""
    images = []
    max_file_size = 5 * 1024 * 1024

    for uploaded_file in uploaded_files:
        if not uploaded_file or not uploaded_file.filename:
            continue

        if len(images) >= 5:
            raise ValueError("You can attach a maximum of 5 images.")

        filename = uploaded_file.filename
        data = uploaded_file.read(max_file_size + 1)

        if len(data) > max_file_size:
            raise ValueError(f"{filename}: The maximum image size is 5 MB.")

        if not data:
            raise ValueError(f"{filename}: The image file is empty.")

        try:
            with Image.open(BytesIO(data)) as image_file:
                image_file.verify()

            with Image.open(BytesIO(data)) as image_file:
                image_format = image_file.format
                image_file.load()

            mime_types = {
                "JPEG": "image/jpeg",
                "PNG": "image/png",
                "WEBP": "image/webp",
            }

            if image_format not in mime_types:
                raise ValueError(
                    f"{filename}: Use a JPEG, PNG or WEBP image."
                )

            data_url = (
                f"data:{mime_types[image_format]};base64,"
                f"{base64.b64encode(data).decode('ascii')}"
            )

            images.append({
                "name": filename,
                "data_url": data_url,
            })

        except ValueError:
            raise
        except Exception:
            raise ValueError(f"{filename}: The image could not be read.")

    return images


def format_ai_report(text):
    """Safely convert AI Markdown into clean HTML for ProofPilot reports."""
    if not text:
        return Markup("")

    text = str(text).replace("\r\n", "\n").replace("\r", "\n")

    # Remove unnecessary escaping before Markdown characters.
    text = re.sub(r"\\([#*`_>])", r"\1", text)

    def inline_format(value):
        value = str(escape(value))
        value = re.sub(r"`([^`]+)`", r"<code>\1</code>", value)
        value = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", value)
        value = re.sub(r"__(.+?)__", r"<strong>\1</strong>", value)
        value = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", value)
        value = re.sub(r"(?<!_)_([^_]+)_(?!_)", r"<em>\1</em>", value)
        return value

    output = []
    paragraph = []
    list_type = None

    def close_paragraph():
        nonlocal paragraph
        if paragraph:
            output.append("<p>" + "<br>".join(
                inline_format(line) for line in paragraph
            ) + "</p>")
            paragraph = []

    def close_list():
        nonlocal list_type
        if list_type:
            output.append(f"</{list_type}>")
            list_type = None

    for raw_line in text.split("\n"):
        line = raw_line.strip()

        if not line:
            close_paragraph()
            close_list()
            continue

        heading = re.match(r"^(#{1,4})\s+(.+)$", line)

        if heading:
            close_paragraph()
            close_list()
            level = min(len(heading.group(1)) + 1, 4)
            output.append(
                f"<h{level}>{inline_format(heading.group(2))}</h{level}>"
            )
            continue

        if re.match(r"^[-*_]{3,}$", line):
            close_paragraph()
            close_list()
            # Skip Markdown horizontal rules for a cleaner report layout.
            continue

        unordered = re.match(r"^[-*+]\s+(.+)$", line)
        ordered = re.match(r"^\d+[.)]\s+(.+)$", line)

        if unordered or ordered:
            close_paragraph()
            required_type = "ul" if unordered else "ol"

            if list_type != required_type:
                close_list()
                output.append(f"<{required_type}>")
                list_type = required_type

            item = unordered.group(1) if unordered else ordered.group(1)
            output.append(f"<li>{inline_format(item)}</li>")
            continue

        quote = re.match(r"^>\s?(.*)$", line)

        if quote:
            close_paragraph()
            close_list()
            output.append(f"<blockquote>{inline_format(quote.group(1))}</blockquote>")
            continue

        close_list()
        paragraph.append(line)

    close_paragraph()
    close_list()

    return Markup("\n".join(output))


app.jinja_env.globals["format_ai_report"] = format_ai_report

print("SERV key detected by app:", bool(os.environ.get("SERV_API_KEY")))

DATABASE = "proofpilot.db"

# WebAuthn / Passkey configuration
WEBAUTHN_RP_ID = os.environ.get("WEBAUTHN_RP_ID", "deutschland-geographical-promoting-length.trycloudflare.com")
WEBAUTHN_RP_NAME = "ProofPilot AI"
WEBAUTHN_ORIGIN = os.environ.get("WEBAUTHN_ORIGIN", "https://deutschland-geographical-promoting-length.trycloudflare.com")


PROFILE_UPLOAD_FOLDER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "profile_uploads"
)

def profile_photo_exists(filename, user_id):
    if not filename or not user_id or os.path.basename(filename) != filename:
        return False
    if not filename.startswith(f"user_{user_id}_"):
        return False
    return os.path.isfile(os.path.join(PROFILE_UPLOAD_FOLDER, filename))


app.jinja_env.globals["profile_photo_exists"] = profile_photo_exists
ALLOWED_PROFILE_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
MAX_PROFILE_PHOTO_SIZE = 2 * 1024 * 1024



def classify_decision_category(decision, analysis=""):
    decision_text = str(decision or "").lower()
    analysis_text = str(analysis or "").lower()

    categories = {
        "Compliance": [
            "compliance", "regulation", "regulatory", "legal",
            "licence", "license", "permit", "tax", "audit",
            "gdpr", "data protection"
        ],
        "Strategy": [
            "strategy", "investment", "invest", "expansion", "expand",
            "growth", "partnership", "acquisition", "market",
            "business model", "startup", "start a business"
        ],
        "Operations": [
            "operations", "staff", "equipment", "inventory",
            "supply chain", "production", "logistics",
            "workflow", "process", "management"
        ],
        "Risk Assessments": [
            "risk assessment", "assess risk", "risk", "uncertainty",
            "mitigation", "contingency", "security", "fraud",
            "exposure"
        ]
    }

    scores = {}

    for category, keywords in categories.items():
        decision_score = sum(
            decision_text.count(keyword) * 3
            for keyword in keywords
        )

        analysis_score = sum(
            analysis_text.count(keyword)
            for keyword in keywords
        )

        scores[category] = decision_score + analysis_score

    best_category = max(scores, key=scores.get)

    if scores[best_category] == 0:
        return "Other"

    return best_category


def init_db():
    if os.environ.get("DATABASE_URL"):
        return

    with sqlite3.connect(DATABASE) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                profile_photo TEXT
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS decision_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                decision TEXT NOT NULL,
                analysis TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                user_id INTEGER REFERENCES users(id)
            )
        """)

        columns = [
            row[1]
            for row in conn.execute("PRAGMA table_info(decision_history)")
        ]

        if "user_id" not in columns:
            conn.execute(
                "ALTER TABLE decision_history ADD COLUMN user_id INTEGER REFERENCES users(id)"
            )

        conn.execute("""
            CREATE TABLE IF NOT EXISTS followup_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                decision_id INTEGER NOT NULL,
                task TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending',
                progress_note TEXT DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (decision_id) REFERENCES decision_history(id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS decision_outcomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                decision_id INTEGER NOT NULL UNIQUE,
                user_id INTEGER NOT NULL,
                expected_outcome TEXT NOT NULL DEFAULT '',
                actual_outcome TEXT NOT NULL,
                outcome_status TEXT NOT NULL,
                lessons_learned TEXT DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (decision_id) REFERENCES decision_history(id),
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS passkey_credentials (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                credential_id TEXT NOT NULL UNIQUE,
                public_key BLOB NOT NULL,
                sign_count INTEGER NOT NULL DEFAULT 0,
                transports TEXT DEFAULT '[]',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS password_reset_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                token_hash TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                used_at TEXT,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)

        conn.commit()

def save_decision(decision, analysis, user_id):
    with sqlite3.connect(DATABASE) as conn:
        conn.execute(
            "INSERT INTO decision_history (decision, analysis, user_id) VALUES (?, ?, ?)",
            (decision, analysis, user_id)
        )
        conn.commit()


def get_history(user_id):
    with sqlite3.connect(DATABASE) as conn:
        return conn.execute(
            "SELECT id, decision, created_at FROM decision_history WHERE user_id = ? ORDER BY id DESC",
            (user_id,)
        ).fetchall()


def get_saved_report(report_id, user_id):
    with sqlite3.connect(DATABASE) as conn:
        return conn.execute(
            "SELECT decision, analysis FROM decision_history WHERE id = ? AND user_id = ?",
            (report_id, user_id)
        ).fetchone()

init_db()


def init_oauth_db():
    with sqlite3.connect(DATABASE) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS oauth_accounts (
                provider TEXT NOT NULL,
                provider_user_id TEXT NOT NULL,
                user_id INTEGER NOT NULL REFERENCES users(id),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (provider, provider_user_id),
                UNIQUE (provider, user_id)
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_oauth_accounts_user_id ON oauth_accounts(user_id)"
        )
        conn.commit()


init_oauth_db()


def valid_auth_csrf():
    submitted = request.form.get("csrf_token", "")
    expected = session.get("auth_csrf_token", "")
    return bool(expected) and secrets.compare_digest(submitted, expected)


def valid_passkey_csrf():
    data = request.get_json(silent=True) or {}
    submitted = data.get("csrf_token", "")
    expected = session.get("auth_csrf_token", "")
    return bool(expected) and secrets.compare_digest(submitted, expected)


@app.route("/register", methods=["GET", "POST"])
def register():
    session.setdefault("auth_csrf_token", secrets.token_hex(32))
    error = ""

    if request.method == "POST":
        if not valid_auth_csrf():
            error = "Security check failed. Please try again."
        else:
            username = request.form.get("username", "").strip()
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")

            if len(username) < 3:
                error = "Username must contain at least 3 characters."
            elif "@" not in email or "." not in email:
                error = "Please enter a valid email address."
            elif len(password) < 8:
                error = "Password must contain at least 8 characters."
            else:
                try:
                    with sqlite3.connect(DATABASE) as conn:
                        existing_users = conn.execute(
                            "SELECT COUNT(*) FROM users"
                        ).fetchone()[0]

                        cursor = conn.execute(
                            "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?) RETURNING id",
                            (username, email, generate_password_hash(password))
                        )

                        user_id = cursor.fetchone()[0]

                        if existing_users == 0:
                            conn.execute(
                                "UPDATE decision_history SET user_id = ? WHERE user_id IS NULL",
                                (user_id,)
                            )

                        conn.commit()


                    # Send a branded welcome email through Brevo
                    api_key = os.environ.get("BREVO_API_KEY")
                    sender = os.environ.get("BREVO_SENDER_EMAIL")

                    if api_key and sender:
                        try:
                            import html

                            dashboard_link = url_for("home", _external=True)

                            payload = {
                                "sender": {"name": "ProofPilot AI", "email": sender},
                                "to": [{"email": email, "name": username}],
                                "subject": "Welcome to ProofPilot AI!",
                                "htmlContent": f"""
                                <div style="margin:0;padding:35px 12px;background:#0B1220;font-family:Arial,sans-serif;">
                                  <div style="max-width:580px;margin:auto;background:#142235;border:1px solid #263B50;border-radius:14px;overflow:hidden;">
                                    <div style="padding:30px 25px;text-align:center;background:#101D30;">
                                      <div style="display:inline-block;width:52px;height:52px;line-height:52px;border:2px solid #2DD4BF;border-radius:50%;color:#2DD4BF;font-size:20px;font-weight:bold;">PP</div>
                                      <div style="margin-top:12px;color:#F1F5F9;font-size:25px;font-weight:bold;">ProofPilot <span style="color:#2DD4BF;">AI</span></div>
                                      <div style="margin-top:7px;color:#94A3B8;font-size:12px;letter-spacing:1px;">MAKE BETTER DECISIONS. BUILD BETTER OUTCOMES.</div>
                                    </div>
                                    <div style="padding:36px 30px;color:#F1F5F9;">
                                      <div style="color:#2DD4BF;font-size:12px;font-weight:bold;letter-spacing:1.5px;">ACCOUNT CREATED SUCCESSFULLY</div>
                                      <h1 style="color:#F1F5F9;font-size:27px;">Welcome to ProofPilot AI!</h1>
                                      <p style="color:#CBD5E1;font-size:15px;line-height:1.8;">Hello {html.escape(username)},</p>
                                      <p style="color:#CBD5E1;font-size:15px;line-height:1.8;">Your ProofPilot AI account has been successfully created. We're delighted to have you on board.</p>
                                      <p style="color:#CBD5E1;font-size:15px;line-height:1.8;">Explore tools designed to help you analyse decisions, evaluate opportunities and build better outcomes.</p>
                                      <div style="text-align:center;margin:30px 0;">
                                        <a href="{dashboard_link}" style="display:inline-block;padding:16px 30px;background:#2DD4BF;color:#0B1220;text-decoration:none;font-size:15px;font-weight:bold;border-radius:8px;">Go to My Dashboard</a>
                                      </div>
                                      <p style="color:#94A3B8;font-size:12px;line-height:1.7;">Your journey towards better decisions starts here.</p>
                                    </div>
                                    <div style="padding:22px;text-align:center;background:#101D30;">
                                      <p style="color:#F1F5F9;font-size:13px;font-weight:bold;">ProofPilot AI</p>
                                      <p style="color:#94A3B8;font-size:11px;">Make Better Decisions. Build Better Outcomes.</p>
                                      <p style="color:#64748B;font-size:10px;">Automated welcome message. Please do not reply.</p>
                                    </div>
                                  </div>
                                </div>
                                """
                            }

                            response = requests.post(
                                "https://api.brevo.com/v3/smtp/email",
                                headers={
                                    "accept": "application/json",
                                    "api-key": api_key,
                                    "content-type": "application/json"
                                },
                                json=payload,
                                timeout=15
                            )

                            if response.status_code not in (200, 201, 202):
                                print("Welcome email delivery error:", response.status_code)

                        except Exception as exc:
                            print("Welcome email error:", str(exc))
                    else:
                        print("Brevo configuration is missing. Welcome email not sent.")

                    session.clear()
                    session["user_id"] = user_id
                    session["username"] = username
                    return redirect(url_for("overview"))

                except sqlite3.IntegrityError:
                    error = "That username or email address is already registered."

    return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Create ProofPilot Account</title>
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
                body {
                    margin:0; min-height:100vh; padding:24px;
                    box-sizing:border-box; display:flex;
                    align-items:center; justify-content:center;
                    background:#0B1220; color:#F1F5F9;
                    font-family:Arial; overflow-x:hidden; overflow-y:auto;
                }
                body::before {
                    content:""; position:fixed; inset:0;
                    background:rgba(5,12,25,0.76); z-index:-1;
                }

                .brand {
                    text-align:center;
                    margin-bottom:24px;
                }
                .brand-mark {
                    width:62px;
                    height:62px;
                    margin:0 auto 12px;
                    border:2px solid #2DD4BF;
                    border-radius:50%;
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    color:#2DD4BF;
                    font-size:23px;
                    font-weight:bold;
                    position:relative;
                    animation:brandPulse 3s ease-in-out infinite;
                    box-shadow:0 0 18px rgba(45,212,191,0.25);
                }
                .brand-mark::after {
                    content:"";
                    position:absolute;
                    inset:-7px;
                    border:1px solid rgba(45,212,191,0.45);
                    border-top-color:transparent;
                    border-radius:50%;
                    animation:brandSpin 7s linear infinite;
                }
                .brand-name {
                    color:#F1F5F9;
                    font-size:24px;
                    font-weight:bold;
                    letter-spacing:0.5px;
                    margin:0;
                }
                .brand-name span { color:#2DD4BF; }
                .brand-tagline {
                    color:#94A3B8;
                    font-size:12px;
                    margin-top:7px;
                    letter-spacing:0.4px;
                }
                @keyframes brandSpin {
                    to { transform:rotate(360deg); }
                }
                @keyframes brandPulse {
                    0%,100% { box-shadow:0 0 12px rgba(45,212,191,0.2); }
                    50% { box-shadow:0 0 25px rgba(45,212,191,0.5); }
                }
                @media (prefers-reduced-motion: reduce) {
                    .brand-mark, .brand-mark::after { animation:none; }
                }

                .box { position:relative; z-index:1; width:100%; max-width:420px; margin:auto; background:rgba(20,34,53,0.92); border:1px solid #2DD4BF; padding:30px; border-radius:16px; box-shadow:0 20px 60px rgba(0,0,0,0.4); backdrop-filter:blur(10px); }
                input, button { box-sizing:border-box; width:100%; padding:13px; margin:10px 0; border-radius:6px; font-size:16px; }
                button { background:#2563eb; color:white; border:0; cursor:pointer; }
                a { color:#38bdf8; }
                .error { color:#f87171; }
                            @media (max-width: 600px) {
                    body { padding:16px; align-items:flex-start; }
                    .box { padding:22px; margin:16px auto; }
                    .brand { margin-bottom:18px; }
                    .brand-name { font-size:22px; }
                }

/* AI Insights stronger Light Mode correction */
html[data-theme="light"] .live-insight-panel {
    background: #ffffff !important;
    color: #222222 !important;
    border: 1px solid #dcdcdc !important;
    box-shadow: 0 4px 16px rgba(0,0,0,.07) !important;
}
html[data-theme="light"] .live-insight-panel p,
html[data-theme="light"] .live-insight-panel li,
html[data-theme="light"] .live-insight-panel ul {
    color: #333333 !important;
}
html[data-theme="light"] .live-insight-panel h2 {
    color: #111111 !important;
}
html[data-theme="light"] .live-insight-panel .visual-stage {
    background-color: #f1f5f9 !important;
    border: 1px solid #cbd5e1 !important;
    opacity: 1 !important;
}
html[data-theme="light"] .patterns .visual-stage {
    background-image:
        linear-gradient(rgba(13,148,136,.16) 1px, transparent 1px),
        linear-gradient(90deg, rgba(13,148,136,.16) 1px, transparent 1px) !important;
}
html[data-theme="light"] .opportunities .visual-stage {
    background: radial-gradient(circle, #fef3c7, #fff7ed) !important;
}
html[data-theme="light"] .risks .visual-stage {
    background: linear-gradient(135deg, #fee2e2, #f8fafc) !important;
}
html[data-theme="light"] .report {
    background: #ffffff !important;
    color: #222222 !important;
    border: 1px solid #e5e5e5 !important;
}
html[data-theme="light"] .report * {
    color: #333333 !important;
}
html[data-theme="light"] .live-insight-empty {
    color: #555555 !important;
}

</style>
        </head>
        <body>
            <div class="box">

                <div class="brand">
                    <div class="brand-mark">PP</div>
                    <p class="brand-name">ProofPilot <span>AI</span></p>
                    <div class="brand-tagline">Make Better Decisions. Build Better Outcomes.</div>
                </div>

                <h1>Create Account</h1>
                {% if error %}<p class="error">{{ error }}</p>{% endif %}
                <form method="POST">
                    <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
                    <input name="username" placeholder="Username" required minlength="3">
                    <input name="email" type="email" placeholder="Email address" required>
                    <input name="password" type="password" placeholder="Password (minimum 8 characters)" required minlength="8">
                    <button type="submit">Create Account</button>
                </form>
                <p>Already registered? <a href="/login">Log in</a></p>
            </div>
        </body>
        </html>
    """, error=error, csrf_token=session["auth_csrf_token"])


@app.route("/passkey/register/options", methods=["POST"])
@login_required
def passkey_register_options():
    if not valid_passkey_csrf():
        return {"error": "Security check failed. Refresh and try again."}, 400

    user_id = session["user_id"]

    with sqlite3.connect(DATABASE) as conn:
        user = conn.execute(
            "SELECT username, email FROM users WHERE id = ?",
            (user_id,)
        ).fetchone()

        existing = conn.execute(
            "SELECT credential_id FROM passkey_credentials WHERE user_id = ?",
            (user_id,)
        ).fetchall()

    if not user:
        return {"error": "Account not found."}, 404

    excluded_credentials = [
        PublicKeyCredentialDescriptor(
            id=base64url_to_bytes(item[0])
        )
        for item in existing
    ]

    options = generate_registration_options(
        rp_id=WEBAUTHN_RP_ID,
        rp_name=WEBAUTHN_RP_NAME,
        user_id=str(user_id).encode("utf-8"),
        user_name=user[1],
        user_display_name=user[0],
        authenticator_selection=AuthenticatorSelectionCriteria(
            authenticator_attachment=None,
            resident_key=ResidentKeyRequirement.PREFERRED,
            user_verification=UserVerificationRequirement.REQUIRED
        ),
        exclude_credentials=excluded_credentials
    )

    session["passkey_register_challenge"] = base64.urlsafe_b64encode(
        options.challenge
    ).rstrip(b"=").decode("utf-8")

    return {
        "options": json.loads(options_to_json(options)),
        "csrf_token": session["auth_csrf_token"]
    }


@app.route("/passkey/register/verify", methods=["POST"])
@login_required
def passkey_register_verify():
    if not valid_passkey_csrf():
        return {"error": "Security check failed. Refresh and try again."}, 400

    challenge_text = session.pop("passkey_register_challenge", None)
    if not challenge_text:
        return {"error": "Registration expired. Please try again."}, 400

    data = request.get_json(silent=True) or {}
    credential = data.get("credential")

    if not isinstance(credential, dict):
        return {"error": "Invalid authenticator response."}, 400

    try:
        verification = verify_registration_response(
            credential=credential,
            expected_challenge=base64url_to_bytes(challenge_text),
            expected_rp_id=WEBAUTHN_RP_ID,
            expected_origin=WEBAUTHN_ORIGIN,
            require_user_verification=True
        )

        credential_id = base64.urlsafe_b64encode(
            verification.credential_id
        ).rstrip(b"=").decode("utf-8")

        response_data = credential.get("response", {})
        transports = response_data.get("transports", [])

        with sqlite3.connect(DATABASE) as conn:
            conn.execute(
                """
                INSERT INTO passkey_credentials
                (user_id, credential_id, public_key, sign_count, transports)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session["user_id"],
                    credential_id,
                    verification.credential_public_key,
                    verification.sign_count,
                    json.dumps(transports)
                )
            )

        return {"success": True, "message": "Passkey registered successfully."}

    except Exception:
        app.logger.exception("Passkey registration verification failed.")
        return {"error": "Passkey registration failed. Please try again."}, 400


@app.route("/passkey/login/options", methods=["POST"])
def passkey_login_options():
    if not valid_passkey_csrf():
        return {"error": "Security check failed. Refresh and try again."}, 400

    data = request.get_json(silent=True) or {}
    email = data.get("email", "").strip().lower()

    with sqlite3.connect(DATABASE) as conn:
        user = conn.execute(
            "SELECT id FROM users WHERE email = ?",
            (email,)
        ).fetchone()

        if not user:
            return {"error": "Passkey sign-in is unavailable for this account."}, 400

        credentials = conn.execute(
            """
            SELECT credential_id
            FROM passkey_credentials
            WHERE user_id = ?
            """,
            (user[0],)
        ).fetchall()

    if not credentials:
        return {"error": "Passkey sign-in is unavailable for this account."}, 400

    allowed_credentials = [
        PublicKeyCredentialDescriptor(
            id=base64url_to_bytes(item[0])
        )
        for item in credentials
    ]

    options = generate_authentication_options(
        rp_id=WEBAUTHN_RP_ID,
        allow_credentials=allowed_credentials,
        user_verification=UserVerificationRequirement.REQUIRED
    )

    session["passkey_login_challenge"] = base64.urlsafe_b64encode(
        options.challenge
    ).rstrip(b"=").decode("utf-8")

    session["passkey_login_user_id"] = user[0]

    return {
        "options": json.loads(options_to_json(options)),
        "csrf_token": session["auth_csrf_token"]
    }


@app.route("/passkey/login/verify", methods=["POST"])
def passkey_login_verify():
    if not valid_passkey_csrf():
        return {"error": "Security check failed. Refresh and try again."}, 400

    challenge_text = session.pop("passkey_login_challenge", None)
    pending_user_id = session.pop("passkey_login_user_id", None)

    if not challenge_text or not pending_user_id:
        return {"error": "Sign-in expired. Please try again."}, 400

    data = request.get_json(silent=True) or {}
    credential = data.get("credential")

    if not isinstance(credential, dict):
        return {"error": "Invalid authenticator response."}, 400

    try:
        credential_id = credential.get("id", "")

        with sqlite3.connect(DATABASE) as conn:
            saved = conn.execute(
                """
                SELECT credential_id, public_key, sign_count
                FROM passkey_credentials
                WHERE credential_id = ? AND user_id = ?
                """,
                (credential_id, pending_user_id)
            ).fetchone()

        if not saved:
            return {"error": "Passkey not recognised."}, 400

        verification = verify_authentication_response(
            credential=credential,
            expected_challenge=base64url_to_bytes(challenge_text),
            expected_rp_id=WEBAUTHN_RP_ID,
            expected_origin=WEBAUTHN_ORIGIN,
            credential_public_key=saved[1],
            credential_current_sign_count=saved[2],
            require_user_verification=True
        )

        if not verification.user_verified:
            return {"error": "Device verification was not completed."}, 400

        with sqlite3.connect(DATABASE) as conn:
            conn.execute(
                """
                UPDATE passkey_credentials
                SET sign_count = ?
                WHERE credential_id = ? AND user_id = ?
                """,
                (
                    verification.new_sign_count,
                    credential_id,
                    pending_user_id
                )
            )

            user = conn.execute(
                """
                SELECT id, username, profile_photo
                FROM users
                WHERE id = ?
                """,
                (pending_user_id,)
            ).fetchone()

        if not user:
            return {"error": "Account not found."}, 400

        session.clear()
        session["user_id"] = user[0]
        session["username"] = user[1]
        session["profile_photo"] = user[2]

        return {"success": True, "redirect": url_for("home")}

    except Exception:
        app.logger.exception("Passkey login verification failed.")
        return {"error": "Passkey sign-in failed. Please try again."}, 400


def finish_oauth_login(provider, claims):
    provider_user_id = str(claims.get("sub") or "").strip()
    email = str(claims.get("email") or "").strip().lower()
    verified_claim = claims.get("email_verified", False)
    email_verified = verified_claim is True or str(verified_claim).lower() in ("true", "1")

    if not provider_user_id:
        return "The identity provider did not return a valid account identifier.", 400

    try:
        with sqlite3.connect(DATABASE) as conn:
            mapping = conn.execute(
                "SELECT user_id FROM oauth_accounts WHERE provider = ? AND provider_user_id = ?",
                (provider, provider_user_id),
            ).fetchone()

            if mapping:
                user = conn.execute(
                    "SELECT id, username, profile_photo FROM users WHERE id = ?",
                    (mapping[0],),
                ).fetchone()
            else:
                if not email or not email_verified:
                    return "Sign-in requires an email address verified by the identity provider.", 400

                user = conn.execute(
                    "SELECT id, username, profile_photo FROM users WHERE email = ?",
                    (email,),
                ).fetchone()

                if user:
                    user_id = user[0]
                else:
                    existing_users = conn.execute(
                        "SELECT COUNT(*) FROM users"
                    ).fetchone()[0]

                    base_username = re.sub(r"[^A-Za-z0-9_]", "", email.split("@")[0])[:18]
                    if len(base_username) < 3:
                        base_username = "pilotuser"

                    username = f"{base_username}_{secrets.token_hex(3)}"
                    while conn.execute(
                        "SELECT 1 FROM users WHERE username = ?",
                        (username,),
                    ).fetchone():
                        username = f"{base_username}_{secrets.token_hex(3)}"

                    cursor = conn.execute(
                        "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?) RETURNING id",
                        (username, email, generate_password_hash(secrets.token_urlsafe(48))),
                    )
                    user_id = cursor.fetchone()[0]

                    if existing_users == 0:
                        conn.execute(
                            "UPDATE decision_history SET user_id = ? WHERE user_id IS NULL",
                            (user_id,),
                        )

                conn.execute(
                    "INSERT INTO oauth_accounts (provider, provider_user_id, user_id) VALUES (?, ?, ?)",
                    (provider, provider_user_id, user_id),
                )

                user = conn.execute(
                    "SELECT id, username, profile_photo FROM users WHERE id = ?",
                    (user_id,),
                ).fetchone()

            conn.commit()

    except sqlite3.IntegrityError:
        # Recover safely if another request linked or created the identity concurrently.
        with sqlite3.connect(DATABASE) as conn:
            mapping = conn.execute(
                "SELECT user_id FROM oauth_accounts WHERE provider = ? AND provider_user_id = ?",
                (provider, provider_user_id),
            ).fetchone()
            user = conn.execute(
                "SELECT id, username, profile_photo FROM users WHERE id = ?",
                (mapping[0],),
            ).fetchone() if mapping else None

    if not user:
        return "Your sign-in could not be linked to a ProofPilot account. Please try again.", 400

    session.clear()
    session["user_id"] = user[0]
    session["username"] = user[1]
    session["profile_photo"] = user[2]
    return redirect(url_for("overview"))


@app.route("/auth/google")
def auth_google():
    if not os.environ.get("GOOGLE_CLIENT_ID") or not os.environ.get("GOOGLE_CLIENT_SECRET"):
        return "Google sign-in is not configured on this server yet.", 503

    return oauth.google.authorize_redirect(
        url_for("auth_google_callback", _external=True)
    )


@app.route("/auth/google/callback")
def auth_google_callback():
    try:
        token = oauth.google.authorize_access_token()
        claims = token.get("userinfo") or {}
        return finish_oauth_login("google", claims)
    except Exception:
        app.logger.exception("Google OAuth callback failed.")
        return "Google sign-in could not be completed. Please try again.", 400


@app.route("/auth/apple")
def auth_apple():
    if not os.environ.get("APPLE_CLIENT_ID") or not apple_client_secret:
        return "Apple sign-in is not configured on this server yet.", 503

    return oauth.apple.authorize_redirect(
        url_for("auth_apple_callback", _external=True),
        response_mode="query",
    )


@app.route("/auth/apple/callback")
def auth_apple_callback():
    try:
        token = oauth.apple.authorize_access_token()
        claims = token.get("userinfo") or {}
        return finish_oauth_login("apple", claims)
    except Exception:
        app.logger.exception("Apple OAuth callback failed.")
        return "Apple sign-in could not be completed. Please try again.", 400


@app.route("/login", methods=["GET", "POST"])
def login():
    session.setdefault("auth_csrf_token", secrets.token_hex(32))
    error = ""

    if request.method == "POST":
        if not valid_auth_csrf():
            error = "Security check failed. Please try again."
        else:
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")

            with sqlite3.connect(DATABASE) as conn:
                user = conn.execute(
                    "SELECT id, username, password_hash, profile_photo FROM users WHERE email = ?",
                    (email,)
                ).fetchone()

            if user and check_password_hash(user[2], password):
                session.clear()
                session["user_id"] = user[0]
                session["username"] = user[1]
                session["profile_photo"] = user[3]
                return redirect(url_for("overview"))

            error = "Incorrect email address or password."

    return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>ProofPilot Login</title>
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
                body {
                    margin:0; min-height:100vh; padding:24px;
                    box-sizing:border-box; display:flex;
                    align-items:center; justify-content:center;
                    background:#0B1220; color:#F1F5F9;
                    font-family:Arial; overflow:hidden;
                }
                body::before {
                    content:""; position:fixed; inset:0;
                    background:rgba(5,12,25,0.76); z-index:-1;
                }

                .brand {
                    text-align:center;
                    margin-bottom:24px;
                }
                .brand-mark {
                    width:62px;
                    height:62px;
                    margin:0 auto 12px;
                    border:2px solid #2DD4BF;
                    border-radius:50%;
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    color:#2DD4BF;
                    font-size:23px;
                    font-weight:bold;
                    position:relative;
                    animation:brandPulse 3s ease-in-out infinite;
                    box-shadow:0 0 18px rgba(45,212,191,0.25);
                }
                .brand-mark::after {
                    content:"";
                    position:absolute;
                    inset:-7px;
                    border:1px solid rgba(45,212,191,0.45);
                    border-top-color:transparent;
                    border-radius:50%;
                    animation:brandSpin 7s linear infinite;
                }
                .brand-name {
                    color:#F1F5F9;
                    font-size:24px;
                    font-weight:bold;
                    letter-spacing:0.5px;
                    margin:0;
                }
                .brand-name span { color:#2DD4BF; }
                .brand-tagline {
                    color:#94A3B8;
                    font-size:12px;
                    margin-top:7px;
                    letter-spacing:0.4px;
                }
                @keyframes brandSpin {
                    to { transform:rotate(360deg); }
                }
                @keyframes brandPulse {
                    0%,100% { box-shadow:0 0 12px rgba(45,212,191,0.2); }
                    50% { box-shadow:0 0 25px rgba(45,212,191,0.5); }
                }
                @media (prefers-reduced-motion: reduce) {
                    .brand-mark, .brand-mark::after { animation:none; }
                }

                .box { position:relative; z-index:1; width:100%; max-width:420px; margin:auto; background:rgba(20,34,53,0.92); border:1px solid #2DD4BF; padding:30px; border-radius:16px; box-shadow:0 20px 60px rgba(0,0,0,0.4); backdrop-filter:blur(10px); }
                input, button { font-size:16px; box-sizing:border-box; width:100%; padding:13px; margin:10px 0; border-radius:6px; }
                button { background:#2563eb; color:white; border:0; cursor:pointer; }
                a { color:#38bdf8; }
                .error { color:#f87171; }

                @media (max-width: 600px) {
                    body {
                        min-height: 100vh;
                        padding: 16px;
                        align-items: flex-start;
                        overflow-x: hidden;
                        overflow-y: auto;
                    }
                    .box {
                        width: 100%;
                        max-width: 420px;
                        box-sizing: border-box;
                        padding: 22px;
                        margin: auto;
                    }
                    .brand { margin-bottom: 18px; }
                    .brand-mark { width: 54px; height: 54px; }
                    .brand-name { font-size: 22px; }
                    h1 { font-size: 26px; }
                    input, button { font-size: 16px; }
                }
</style>
        </head>
        <body>
            <div class="box">

                <div class="brand">
                    <div class="brand-mark">PP</div>
                    <p class="brand-name">ProofPilot <span>AI</span></p>
                    <div class="brand-tagline">Make Better Decisions. Build Better Outcomes.</div>
                </div>

                <h1>Log In</h1>
                {% if error %}<p class="error">{{ error }}</p>{% endif %}
                <form method="POST">
                    <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
                    <input name="email" type="email" placeholder="Email address" required>
                    <input name="password" type="password" placeholder="Password" required>
                    <button type="submit">Log In</button>
                </form>

                <div style="display:flex;align-items:center;gap:12px;margin:22px 0;color:#94a3b8;">
                    <span style="flex:1;height:1px;background:#334155;"></span>
                    OR
                    <span style="flex:1;height:1px;background:#334155;"></span>
                </div>

                <button type="button" id="passkeyLoginButton"
                    onclick="loginWithPasskey()"
                    style="width:100%;background:#0f766e;color:white;border:1px solid #2dd4bf;padding:13px;border-radius:8px;cursor:pointer;">
                    Sign in with Passkey
                </button>

                <div id="passkeyLoginStatus"
                    role="status"
                    style="margin-top:12px;color:#94a3b8;font-size:13px;"></div>

                <script>
                const loginCsrfToken = {{ csrf_token|tojson }};

                function decodePasskeyBytes(value) {
                    const padded = value.replace(/-/g, "+").replace(/_/g, "/")
                        + "=".repeat((4 - value.length % 4) % 4);
                    const binary = atob(padded);
                    return Uint8Array.from(binary, c => c.charCodeAt(0));
                }

                async function loginWithPasskey() {
                    const email = document.querySelector('input[name="email"]').value.trim();
                    const button = document.getElementById("passkeyLoginButton");
                    const status = document.getElementById("passkeyLoginStatus");

                    if (!email) {
                        status.textContent = "Enter your email address first.";
                        return;
                    }

                    if (!window.PublicKeyCredential || !navigator.credentials) {
                        status.textContent = "Passkeys are not supported by this browser.";
                        return;
                    }

                    button.disabled = true;
                    status.textContent = "Preparing passkey sign-in...";

                    try {
                        const optionsResponse = await fetch("/passkey/login/options", {
                            method: "POST",
                            headers: {"Content-Type": "application/json"},
                            body: JSON.stringify({
                                email: email,
                                csrf_token: loginCsrfToken
                            })
                        });

                        const optionsData = await optionsResponse.json();

                        if (!optionsResponse.ok) {
                            throw new Error(optionsData.error || "Could not start passkey sign-in.");
                        }

                        const publicKey = optionsData.options;
                        publicKey.challenge = decodePasskeyBytes(publicKey.challenge);

                        if (publicKey.allowCredentials) {
                            publicKey.allowCredentials = publicKey.allowCredentials.map(item => ({
                                ...item,
                                id: decodePasskeyBytes(item.id)
                            }));
                        }

                        status.textContent = "Verify your identity on your device...";

                        const credential = await navigator.credentials.get({
                            publicKey: publicKey
                        });

                        const verifyResponse = await fetch("/passkey/login/verify", {
                            method: "POST",
                            headers: {"Content-Type": "application/json"},
                            body: JSON.stringify({
                                csrf_token: loginCsrfToken,
                                credential: credential.toJSON()
                            })
                        });

                        const verifyData = await verifyResponse.json();

                        if (!verifyResponse.ok) {
                            throw new Error(verifyData.error || "Passkey sign-in failed.");
                        }

                        status.textContent = "Sign-in successful. Redirecting...";
                        window.location.href = verifyData.redirect;

                    } catch (error) {
                        status.textContent = error.name === "NotAllowedError"
                            ? "Passkey sign-in was cancelled or timed out."
                            : error.message;
                    } finally {
                        button.disabled = false;
                    }
                }
                </script>
                <p style="text-align:right; margin-top:4px;">
                    <a href="/forgot-password">Forgot Password?</a>
                </p>
                <p>New here? <a href="/register">Create an account</a></p>
            </div>
        </body>
        </html>
    """, error=error, csrf_token=session["auth_csrf_token"])



@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    session.setdefault("auth_csrf_token", secrets.token_hex(32))
    message = ""

    if request.method == "POST":
        if not valid_auth_csrf():
            message = "Security check failed. Please try again."
        else:
            email = request.form.get("email", "").strip().lower()

            with sqlite3.connect(DATABASE) as conn:
                user = conn.execute(
                    "SELECT id, email FROM users WHERE email = ?", (email,)
                ).fetchone()

            if user:
                token = secrets.token_urlsafe(32)
                token_hash = hashlib.sha256(token.encode()).hexdigest()
                now = datetime.now(timezone.utc)
                expires = (now + timedelta(minutes=15)).isoformat(timespec="seconds")

                with sqlite3.connect(DATABASE) as conn:
                    conn.execute(
                        "DELETE FROM password_reset_tokens WHERE user_id = ?",
                        (user[0],)
                    )
                    conn.execute(
                        """INSERT INTO password_reset_tokens
                        (user_id, token_hash, expires_at) VALUES (?, ?, ?)""",
                        (user[0], token_hash, expires)
                    )

                api_key = os.environ.get("BREVO_API_KEY")
                sender = os.environ.get("BREVO_SENDER_EMAIL")

                if api_key and sender:
                    reset_link = url_for(
                        "reset_password", token=token, _external=True
                    )

                    payload = {
                        "sender": {"name": "ProofPilot AI", "email": sender},
                        "to": [{"email": user[1]}],
                        "subject": "Reset your ProofPilot AI password",
                        "htmlContent": f"""
                        <div style="margin:0;padding:35px 12px;background-color:#0B1220;font-family:Arial,Helvetica,sans-serif;">
                            <div style="max-width:580px;margin:0 auto;background-color:#142235;border:1px solid #263B50;border-radius:14px;overflow:hidden;">
                                <div style="padding:30px 25px;text-align:center;background-color:#101D30;border-bottom:1px solid #263B50;">
                                    <div style="display:inline-block;width:52px;height:52px;line-height:52px;border:2px solid #2DD4BF;border-radius:50%;color:#2DD4BF;font-size:20px;font-weight:bold;">PP</div>
                                    <div style="margin-top:12px;color:#F1F5F9;font-size:25px;font-weight:bold;">ProofPilot <span style="color:#2DD4BF;">AI</span></div>
                                    <div style="margin-top:7px;color:#94A3B8;font-size:12px;letter-spacing:1px;">MAKE BETTER DECISIONS. BUILD BETTER OUTCOMES.</div>
                                </div>

                                <div style="padding:36px 30px;color:#F1F5F9;">
                                    <div style="margin-bottom:20px;color:#2DD4BF;font-size:12px;font-weight:bold;letter-spacing:1.5px;">ACCOUNT SECURITY</div>
                                    <h1 style="margin:0 0 18px;color:#F1F5F9;font-size:27px;line-height:1.3;">Let's get you back in.</h1>
                                    <p style="margin:0 0 18px;color:#CBD5E1;font-size:15px;line-height:1.8;">We received a request to reset the password for your ProofPilot AI account.</p>
                                    <p style="margin:0 0 26px;color:#CBD5E1;font-size:15px;line-height:1.8;">Use the secure button below to choose a new password and regain access to your account.</p>

                                    <div style="text-align:center;margin:30px 0;">
                                        <a href="{reset_link}" style="display:inline-block;padding:16px 30px;background-color:#2DD4BF;color:#0B1220;text-decoration:none;font-size:15px;font-weight:bold;border-radius:8px;">Reset My Password</a>
                                    </div>

                                    <div style="margin:28px 0;padding:18px;background-color:#0B1728;border:1px solid #294157;border-radius:9px;">
                                        <div style="margin-bottom:10px;color:#2DD4BF;font-size:14px;font-weight:bold;">A quick security note</div>
                                        <p style="margin:0 0 9px;color:#CBD5E1;font-size:13px;line-height:1.7;">&#8226; This reset link expires in <strong style="color:#F1F5F9;">15 minutes</strong>.</p>
                                        <p style="margin:0 0 9px;color:#CBD5E1;font-size:13px;line-height:1.7;">&#8226; The link can be used only once.</p>
                                        <p style="margin:0;color:#CBD5E1;font-size:13px;line-height:1.7;">&#8226; If you did not request this change, you can safely ignore this email. Your password will remain unchanged.</p>
                                    </div>

                                    <p style="margin:25px 0 8px;color:#94A3B8;font-size:12px;line-height:1.7;">If the button doesn't work, copy and paste this address into your browser:</p>
                                    <p style="margin:0;overflow-wrap:anywhere;color:#2DD4BF;font-size:12px;line-height:1.7;">{reset_link}</p>
                                </div>

                                <div style="padding:22px;text-align:center;background-color:#101D30;border-top:1px solid #263B50;">
                                    <p style="margin:0 0 7px;color:#F1F5F9;font-size:13px;font-weight:bold;">ProofPilot AI</p>
                                    <p style="margin:0;color:#94A3B8;font-size:11px;line-height:1.6;">Make Better Decisions. Build Better Outcomes.</p>
                                    <p style="margin:12px 0 0;color:#64748B;font-size:10px;">Automated account security notification. Please do not reply.</p>
                                </div>
                            </div>
                        </div>
                        """
                    }

                    try:
                        response = requests.post(
                            "https://api.brevo.com/v3/smtp/email",
                            headers={
                                "accept": "application/json",
                                "api-key": api_key,
                                "content-type": "application/json"
                            },
                            json=payload,
                            timeout=15
                        )
                        if response.status_code not in (200, 201, 202):
                            print("Brevo delivery error:", response.status_code)
                    except requests.RequestException as exc:
                        print("Brevo connection error:", str(exc))
                else:
                    print("Brevo configuration is missing.")

            message = (
                "If an account exists with that email address, "
                "a password reset link will be sent shortly."
            )

    return render_template_string("""
    <!DOCTYPE html><html><head>
    <title>Forgot Password - ProofPilot AI</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
    body{margin:0;min-height:100vh;padding:24px;box-sizing:border-box;display:flex;align-items:center;justify-content:center;background:#0B1220;color:#F1F5F9;font-family:Arial}
    .box{width:100%;max-width:420px;background:#142235;border:1px solid #2DD4BF;padding:30px;border-radius:16px;box-sizing:border-box}
    input,button{box-sizing:border-box;width:100%;padding:13px;margin:10px 0;border-radius:6px;font-size:16px}
    input{background:#0B1220;color:white;border:1px solid #475569}
    button{background:#2DD4BF;color:#0B1220;border:0;cursor:pointer;font-weight:bold}
    a{color:#2DD4BF}.message{color:#2DD4BF;line-height:1.6}
    @media(max-width:600px){body{padding:16px;align-items:flex-start}.box{padding:22px;margin:16px auto}h1{font-size:25px}}
    </style></head><body><div class="box">
    <h1>Forgot Password?</h1>
    <p>Enter your registered email address. If an account exists, we'll send a reset link.</p>
    {% if message %}<p class="message">{{ message }}</p>{% endif %}
    <form method="POST">
    <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
    <input name="email" type="email" placeholder="Email address" required>
    <button type="submit">Send Reset Link</button>
    </form><p><a href="/login">Back to Login</a></p>
    </div></body></html>
    """, message=message, csrf_token=session["auth_csrf_token"])


@app.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token):
    session.setdefault("auth_csrf_token", secrets.token_hex(32))
    error = ""
    success = False

    token_hash = hashlib.sha256(token.encode()).hexdigest()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with sqlite3.connect(DATABASE) as conn:
        record = conn.execute(
            """SELECT user_id FROM password_reset_tokens
            WHERE token_hash = ? AND used_at IS NULL AND expires_at > ?""",
            (token_hash, now)
        ).fetchone()

    if not record:
        error = "This reset link is invalid, expired, or already used."
    elif request.method == "POST":
        if not valid_auth_csrf():
            error = "Security check failed. Please try again."
        else:
            password = request.form.get("password", "")
            confirm = request.form.get("confirm_password", "")

            if len(password) < 8:
                error = "Your password must contain at least 8 characters."
            elif password != confirm:
                error = "The passwords do not match."
            else:
                with sqlite3.connect(DATABASE) as conn:
                    updated = conn.execute(
                        """UPDATE password_reset_tokens SET used_at = ?
                        WHERE token_hash = ? AND used_at IS NULL AND expires_at > ?""",
                        (now, token_hash, now)
                    ).rowcount

                    if updated:
                        conn.execute(
                            "UPDATE users SET password_hash = ? WHERE id = ?",
                            (generate_password_hash(password), record[0])
                        )
                        success = True
                    else:
                        error = "This reset link has expired or already been used."

    return render_template_string("""
    <!DOCTYPE html><html><head>
    <title>Reset Password - ProofPilot AI</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
    body{margin:0;min-height:100vh;padding:24px;box-sizing:border-box;display:flex;align-items:center;justify-content:center;background:#0B1220;color:#F1F5F9;font-family:Arial}
    .box{width:100%;max-width:420px;background:#142235;border:1px solid #2DD4BF;padding:30px;border-radius:16px;box-sizing:border-box}
    input,button{box-sizing:border-box;width:100%;padding:13px;margin:10px 0;border-radius:6px;font-size:16px}
    input{background:#0B1220;color:white;border:1px solid #475569}
    button{background:#2DD4BF;color:#0B1220;border:0;cursor:pointer;font-weight:bold}
    a{color:#2DD4BF}.error{color:#f87171}.success{color:#2DD4BF}
    @media(max-width:600px){body{padding:16px;align-items:flex-start}.box{padding:22px;margin:16px auto}h1{font-size:25px}}
    </style></head><body><div class="box">
    {% if success %}
    <h1 class="success">Password Updated</h1>
    <p>Your password has been changed successfully.</p>
    <p><a href="/login">Return to Login</a></p>
    {% elif valid_token %}
    <h1>Choose a New Password</h1>
    {% if error %}<p class="error">{{ error }}</p>{% endif %}
    <form method="POST">
    <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
    <input name="password" type="password" placeholder="New password (minimum 8 characters)" minlength="8" required>
    <input name="confirm_password" type="password" placeholder="Confirm new password" minlength="8" required>
    <button type="submit">Update Password</button>
    </form>
    <p><a href="/login">Back to Login</a></p>
    {% else %}
    <h1 class="error">Reset Link Unavailable</h1>
    <p>{{ error }}</p>
    <p><a href="/forgot-password">Request another reset link</a></p>
    {% endif %}
    </div></body></html>
    """, error=error, success=success, valid_token=bool(record) and not success,
    csrf_token=session["auth_csrf_token"])



@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))




def save_profile_image(upload, user_id):
    if not upload or not upload.filename:
        return None, "Please select an image first."

    extension = upload.filename.rsplit(".", 1)[-1].lower() if "." in upload.filename else ""

    if extension not in ALLOWED_PROFILE_EXTENSIONS:
        return None, "Please upload a PNG, JPG, JPEG, or WEBP image."

    data = upload.read(MAX_PROFILE_PHOTO_SIZE + 1)

    if not data:
        return None, "The selected file is empty."

    if len(data) > MAX_PROFILE_PHOTO_SIZE:
        return None, "Your profile photo must be 2 MB or smaller."

    try:
        with Image.open(BytesIO(data)) as check_image:
            actual_format = check_image.format
            check_image.verify()

        format_extensions = {
            "PNG": "png",
            "JPEG": "jpg",
            "WEBP": "webp"
        }

        if actual_format not in format_extensions:
            return None, "The file content is not a supported image."

        with Image.open(BytesIO(data)) as source:
            source.load()

            if source.width * source.height > 20_000_000:
                return None, "The image dimensions are too large."

            source.thumbnail((512, 512))

            if actual_format == "JPEG":
                clean_image = source.convert("RGB")
            elif actual_format == "PNG":
                clean_image = source.convert("RGBA")
            else:
                clean_image = source.convert("RGBA")

            os.makedirs(PROFILE_UPLOAD_FOLDER, exist_ok=True)

            saved_extension = format_extensions[actual_format]
            filename = f"user_{user_id}_{secrets.token_hex(16)}.{saved_extension}"
            destination = os.path.join(PROFILE_UPLOAD_FOLDER, filename)

            clean_image.save(destination, format=actual_format)

        return filename, None

    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        return None, "The selected file is not a valid or safe image."


@app.route("/profile-photo/<filename>")
@login_required
def profile_photo(filename):
    if os.path.basename(filename) != filename:
        return "Not found", 404

    with sqlite3.connect(DATABASE) as conn:
        user = conn.execute(
            "SELECT profile_photo FROM users WHERE id = ?",
            (session["user_id"],)
        ).fetchone()

    if (
        user is None
        or user[0] != filename
        or not filename.startswith(f"user_{session['user_id']}_")
    ):
        return "Not found", 404

    return send_from_directory(PROFILE_UPLOAD_FOLDER, filename)


@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    session.setdefault("auth_csrf_token", secrets.token_hex(32))
    message = ""
    message_type = "success"

    with sqlite3.connect(DATABASE) as conn:
        conn.row_factory = sqlite3.Row
        user = conn.execute(
            "SELECT id, username, email, password_hash, profile_photo FROM users WHERE id = ?",
            (session["user_id"],)
        ).fetchone()

        if user is None:
            session.clear()
            return redirect(url_for("login"))

        if request.method == "POST":
            if not valid_auth_csrf():
                message = "Security check failed. Please refresh and try again."
                message_type = "error"
            else:
                action = request.form.get("action", "")

                if action == "profile":
                    username = request.form.get("username", "").strip()
                    email = request.form.get("email", "").strip().lower()

                    if len(username) < 3:
                        message = "Username must contain at least 3 characters."
                        message_type = "error"
                    elif "@" not in email or "." not in email:
                        message = "Please enter a valid email address."
                        message_type = "error"
                    else:
                        duplicate = conn.execute(
                            "SELECT id FROM users WHERE (username = ? OR email = ?) AND id != ?",
                            (username, email, session["user_id"])
                        ).fetchone()

                        if duplicate:
                            message = "That username or email is already in use."
                            message_type = "error"
                        else:
                            conn.execute(
                                "UPDATE users SET username = ?, email = ? WHERE id = ?",
                                (username, email, session["user_id"])
                            )
                            conn.commit()
                            session["username"] = username
                            message = "Your account details have been updated."

                elif action == "password":
                    current_password = request.form.get("current_password", "")
                    new_password = request.form.get("new_password", "")
                    confirm_password = request.form.get("confirm_password", "")

                    if not check_password_hash(user["password_hash"], current_password):
                        message = "Your current password is incorrect."
                        message_type = "error"
                    elif len(new_password) < 8:
                        message = "Your new password must contain at least 8 characters."
                        message_type = "error"
                    elif new_password != confirm_password:
                        message = "The new passwords do not match."
                        message_type = "error"
                    else:
                        new_hash = generate_password_hash(new_password)
                        conn.execute(
                            "UPDATE users SET password_hash = ? WHERE id = ?",
                            (new_hash, session["user_id"])
                        )
                        conn.commit()
                        message = "Your password has been changed successfully."
                elif action == "photo":
                    photo = request.files.get("profile_photo")
                    new_filename, photo_error = save_profile_image(
                        photo, session["user_id"]
                    )

                    if photo_error:
                        message = photo_error
                        message_type = "error"
                    else:
                        old_filename = user["profile_photo"]

                        conn.execute(
                            "UPDATE users SET profile_photo = ? WHERE id = ?",
                            (new_filename, session["user_id"])
                        )
                        conn.commit()
                        session["profile_photo"] = new_filename

                        if old_filename and old_filename.startswith(
                            f"user_{session['user_id']}_"
                        ):
                            old_path = os.path.join(
                                PROFILE_UPLOAD_FOLDER, old_filename
                            )
                            if os.path.isfile(old_path):
                                os.remove(old_path)

                        message = "Your profile photo has been updated."

                elif action == "remove_photo":
                    old_filename = user["profile_photo"]

                    conn.execute(
                        "UPDATE users SET profile_photo = NULL WHERE id = ?",
                        (session["user_id"],)
                    )
                    conn.commit()
                    session.pop("profile_photo", None)

                    if old_filename and old_filename.startswith(
                        f"user_{session['user_id']}_"
                    ):
                        old_path = os.path.join(
                            PROFILE_UPLOAD_FOLDER, old_filename
                        )
                        if os.path.isfile(old_path):
                            os.remove(old_path)

                    message = "Your profile photo has been removed."

                else:
                    message = "Invalid settings request."
                    message_type = "error"

        user = conn.execute(
            "SELECT username, email, profile_photo FROM users WHERE id = ?",
            (session["user_id"],)
        ).fetchone()

    return render_template_string("""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Account Settings | ProofPilot AI</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='proofpilot-theme.css') }}">
        <style>
            body {
                margin: 0;
                padding: 30px;
                background: #020617;
                color: #e2e8f0;
                font-family: Arial, sans-serif;
            }
            .settings-container {
                max-width: 700px;
                margin: 35px auto;
            }
            h1 { color: #38bdf8; }
            .settings-card {
                margin-top: 22px;
                padding: 25px;
                background: #0f172a;
                border: 1px solid #334155;
                border-radius: 14px;
            }
            .settings-card h2 {
                margin-top: 0;
                color: #f8fafc;
                font-size: 19px;
            }
            label {
                display: block;
                margin: 16px 0 7px;
                color: #cbd5e1;
                font-size: 14px;
            }
            input {
                box-sizing: border-box;
                width: 100%;
                padding: 12px;
                background: #020617;
                color: white;
                border: 1px solid #475569;
                border-radius: 7px;
                font-size: 15px;
            }
            button {
                margin-top: 20px;
                padding: 11px 18px;
                background: #0284c7;
                color: white;
                border: none;
                border-radius: 7px;
                font-weight: bold;
                cursor: pointer;
            }
            button:hover { background: #0369a1; }
            .notice {
                padding: 13px;
                border-radius: 8px;
                margin-top: 18px;
            }
            .success {
                background: #064e3b;
                color: #a7f3d0;
            }
            .error {
                background: #7f1d1d;
                color: #fecaca;
            }
            .back-link {
                display: inline-block;
                margin-top: 25px;
                color: #38bdf8;
                text-decoration: none;
            }

/* ProofPilot AI shared page branding */
.pp-brand {
    text-align: center;
    margin: 0 auto 25px;
    padding: 8px 0 4px;
}
.pp-brand-mark {
    width: 54px;
    height: 54px;
    margin: 0 auto 10px;
    border: 2px solid #2dd4bf;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #2dd4bf;
    font-size: 21px;
    font-weight: 800;
    box-shadow: 0 0 18px rgba(45,212,191,.22);
    animation: ppBrandPulse 3s ease-in-out infinite;
}
.pp-brand-name {
    margin: 0;
    color: #f1f5f9;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: .3px;
}
.pp-brand-name span {
    color: #2dd4bf;
}
.pp-brand-tagline {
    margin-top: 6px;
    color: #94a3b8;
    font-size: 12px;
    letter-spacing: .5px;
}
@keyframes ppBrandPulse {
    0%, 100% {
        box-shadow: 0 0 12px rgba(45,212,191,.16);
    }
    50% {
        box-shadow: 0 0 24px rgba(45,212,191,.38);
    }
}
@media (prefers-reduced-motion: reduce) {
    .pp-brand-mark {
        animation: none;
    }
}

@media (max-width: 600px) {
    body {
        padding: 16px;
        overflow-x: hidden;
    }
    .settings-container {
        width: 100%;
        margin: 16px auto;
    }
    h1 {
        font-size: 26px;
    }
    .settings-card {
        padding: 18px;
        margin-top: 16px;
    }
    .settings-card h2 {
        font-size: 18px;
    }
    input {
        font-size: 16px;
    }
    button {
        width: 100%;
        min-height: 44px;
    }
    .pp-brand {
        margin-bottom: 12px;
    }
}

/* Shared ProofPilot navigation */
body {
    padding-left: 285px !important;
}
.pp-brand {
    display: none !important;
}
.sidebar {
    position: fixed;
    top: 0;
    left: 0;
    bottom: 0;
    width: 260px;
    padding: 28px 18px;
    background: #101c2d;
    border-right: 1px solid #26394d;
    z-index: 1000;
    overflow-y: auto;
}
.sidebar-brand {
    color: #f1f5f9;
    font-size: 22px;
    font-weight: 800;
    margin: 0 0 30px 8px;
}
.sidebar-brand span { color: #2dd4bf; }
.sidebar-label {
    margin: 24px 10px 10px;
    color: #718096;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}
.sidebar a {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 11px;
    margin: 4px 0;
    border-radius: 10px;
    color: #a8b6c8;
    text-decoration: none;
    font-size: 13px;
    font-weight: 600;
    transition: background .18s ease, color .18s ease;
}
.sidebar a:hover,
.sidebar a.active {
    color: #5eead4;
    background: rgba(45, 212, 191, .12);
}
.nav-badge {
    width: 32px;
    height: 32px;
    flex: 0 0 32px;
    display: grid;
    place-items: center;
    border-radius: 9px;
    background: #1b2b40;
    border: 1px solid #2b4057;
    color: #a8c1d4;
}
.nav-badge svg {
    width: 17px;
    height: 17px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.7;
    stroke-linecap: round;
    stroke-linejoin: round;
}
.sidebar a.active .nav-badge {
    color: #5eead4;
    background: rgba(45, 212, 191, .13);
    border-color: rgba(45, 212, 191, .28);
}
.theme-toggle {
    width: 100%;
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 0 0 22px;
    padding: 11px 12px;
    border: 1px solid #2b4057;
    border-radius: 10px;
    background: #17263a;
    color: #dbe7f2;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
}
.theme-toggle svg {
    width: 17px;
    height: 17px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.8;
}
.sidebar-toggle {
    display: none;
    position: fixed;
    top: 14px;
    left: 14px;
    z-index: 1102;
    width: 44px;
    height: 44px;
    border: 1px solid #2b4057;
    border-radius: 12px;
    background: #101c2d;
    color: #e2e8f0;
    font-size: 22px;
    cursor: pointer;
}
.sidebar-backdrop { display: none; }
@media (max-width: 760px) {
    body {
        padding: 78px 14px 24px !important;
    }
    .sidebar {
        width: 270px;
        transform: translateX(-105%);
        transition: transform .24s ease;
        z-index: 1101;
    }
    .sidebar.open { transform: translateX(0); }
    .sidebar-toggle { display: block; }
    .sidebar-backdrop.show {
        display: block;
        position: fixed;
        inset: 0;
        z-index: 1100;
        background: rgba(2, 6, 23, .65);
    }
}

/* Shared ProofPilot light theme */
html[data-theme="light"] body {
    background: #f4f7fb !important;
    color: #172033 !important;
}
html[data-theme="light"] .sidebar {
    background: #ffffff !important;
    border-right-color: #e2e8f0 !important;
    box-shadow: 4px 0 22px rgba(15, 23, 42, .05);
}
html[data-theme="light"] .sidebar-brand,
html[data-theme="light"] h1,
html[data-theme="light"] .settings-card h2 {
    color: #172033 !important;
}
html[data-theme="light"] .sidebar a { color: #475569 !important; }
html[data-theme="light"] .sidebar a:hover,
html[data-theme="light"] .sidebar a.active {
    color: #0f766e !important;
    background: #e6f7f4 !important;
}
html[data-theme="light"] .nav-badge {
    background: #f1f5f9 !important;
    border-color: #dbe3ec !important;
    color: #475569 !important;
}
html[data-theme="light"] .theme-toggle {
    background: #f1f5f9 !important;
    color: #334155 !important;
    border-color: #dbe3ec !important;
}
html[data-theme="light"] .sidebar-toggle {
    background: #ffffff !important;
    color: #172033 !important;
    border-color: #dbe3ec !important;
}
html[data-theme="light"] .settings-card,
html[data-theme="light"] .profile-container,
html[data-theme="light"] .panel,
html[data-theme="light"] .card,
html[data-theme="light"] .memory-stat-card,
html[data-theme="light"] .memory-stat-panel,
html[data-theme="light"] .memory-timeline-panel,
html[data-theme="light"] .sorting-panel,
html[data-theme="light"] .live-insight-panel {
    background: #ffffff !important;
    color: #334155 !important;
    border-color: #e2e8f0 !important;
    box-shadow: 0 8px 24px rgba(15, 23, 42, .05) !important;
}
html[data-theme="light"] label,
html[data-theme="light"] p,
html[data-theme="light"] .field-label,
html[data-theme="light"] .field-value,
html[data-theme="light"] .sorting-description {
    color: #475569;
}
html[data-theme="light"] input,
html[data-theme="light"] select,
html[data-theme="light"] textarea {
    background: #ffffff !important;
    color: #172033 !important;
    border-color: #cbd5e1 !important;
}
html[data-theme="light"] a { color: #0f766e; }


/* =========================================
   PROOFPILOT CLEAN WHITE LIGHT MODE
   ========================================= */

html[data-theme="light"],
html[data-theme="light"] body {
    background: #ffffff !important;
    color: #171717 !important;
}

/* Main application surfaces */
html[data-theme="light"] main,
html[data-theme="light"] .main-content,
html[data-theme="light"] .container,
html[data-theme="light"] .content {
    background: #ffffff !important;
    color: #171717 !important;
}

/* Sidebar and navigation */
html[data-theme="light"] .sidebar {
    background: #ffffff !important;
    border-right-color: #e5e5e5 !important;
    box-shadow: none !important;
}

html[data-theme="light"] .sidebar a {
    color: #404040 !important;
}

html[data-theme="light"] .sidebar a:hover,
html[data-theme="light"] .sidebar a.active {
    background: #f5f5f5 !important;
    color: #171717 !important;
}

/* Headings */
html[data-theme="light"] h1,
html[data-theme="light"] h2,
html[data-theme="light"] h3,
html[data-theme="light"] h4,
html[data-theme="light"] h5,
html[data-theme="light"] h6,
html[data-theme="light"] strong {
    color: #171717 !important;
}

/* Normal text */
html[data-theme="light"] p,
html[data-theme="light"] li,
html[data-theme="light"] label,
html[data-theme="light"] .field-label,
html[data-theme="light"] .field-value,
html[data-theme="light"] .sorting-description {
    color: #444444 !important;
}

/* Cards, panels and content containers */
html[data-theme="light"] .card,
html[data-theme="light"] .panel,
html[data-theme="light"] .chart-card,
html[data-theme="light"] .settings-card,
html[data-theme="light"] .profile-container,
html[data-theme="light"] .memory-stat-card,
html[data-theme="light"] .memory-stat-panel,
html[data-theme="light"] .memory-timeline-panel,
html[data-theme="light"] .sorting-panel,
html[data-theme="light"] .live-insight-panel,
html[data-theme="light"] .decision-composer,
html[data-theme="light"] .score-summary {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04) !important;
}

/* Form controls */
html[data-theme="light"] input,
html[data-theme="light"] textarea,
html[data-theme="light"] select {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #d4d4d4 !important;
}

html[data-theme="light"] input::placeholder,
html[data-theme="light"] textarea::placeholder {
    color: #888888 !important;
}

/* Small controls */
html[data-theme="light"] .theme-toggle,
html[data-theme="light"] .sidebar-toggle,
html[data-theme="light"] .composer-icon-button,
html[data-theme="light"] .composer-preview {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
}

/* Analysis and code surfaces */
html[data-theme="light"] .analysis,
html[data-theme="light"] .analysis p,
html[data-theme="light"] .analysis li {
    color: #333333 !important;
}

html[data-theme="light"] .analysis code,
html[data-theme="light"] .analysis blockquote {
    background: #f5f5f5 !important;
    color: #222222 !important;
}

/* Mobile dashboard */
html[data-theme="light"] .dashboard-mobile-header {
    background: #ffffff !important;
    border-bottom-color: #e5e5e5 !important;
}

html[data-theme="light"] .dashboard-mobile-avatar-initial {
    background: #f5f5f5 !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
}


/* AI Insights Light Mode readability */
html[data-theme="light"] .report,
html[data-theme="light"] .report * {
    color: #262626 !important;
}
html[data-theme="light"] .report {
    background: #ffffff !important;
    border-color: #e5e5e5 !important;
}
html[data-theme="light"] .live-insight-panel {
    background: #ffffff !important;
    color: #171717 !important;
}
html[data-theme="light"] .live-insight-panel h2 {
    color: #171717 !important;
}
html[data-theme="light"] .live-insight-panel ul,
html[data-theme="light"] .live-insight-panel li {
    color: #404040 !important;
}
html[data-theme="light"] .live-insight-empty {
    color: #666666 !important;
}
html[data-theme="light"] .live-insight-panel .visual-stage {
    border-color: #cbd5e1 !important;
    opacity: 1 !important;
}
html[data-theme="light"] .patterns .visual-stage {
    background-color: #f0fdfa !important;
}
html[data-theme="light"] .opportunities .visual-stage {
    background: radial-gradient(circle, #fef3c7, #fff7ed) !important;
}
html[data-theme="light"] .risks .visual-stage {
    background: linear-gradient(135deg, #fff1f2, #f8fafc) !important;
}

/* PROOFPILOT ACCOUNT PAGE REFRESH ? SETTINGS */
.settings-container {
    width: 100%;
    max-width: 760px;
    margin: 30px auto 64px;
}
.settings-container > h1 {
    margin: 0 0 10px;
    color: #f8fafc;
    font-size: clamp(28px, 4vw, 36px);
    font-weight: 800;
    letter-spacing: -1.1px;
    line-height: 1.2;
}
.settings-container > p {
    margin: 0 0 28px;
    color: #94a3b8;
    font-size: 15px;
    line-height: 1.7;
}
.settings-container .settings-card {
    margin-top: 18px;
    padding: 26px;
    background: linear-gradient(145deg, #111f33, #0d1728);
    border: 1px solid rgba(148, 163, 184, .16);
    border-radius: 18px;
    box-shadow: 0 12px 30px rgba(0, 0, 0, .14);
}
.settings-container .settings-card h2 {
    margin: 0 0 20px;
    color: #f1f5f9;
    font-size: 18px;
    font-weight: 750;
    letter-spacing: -.3px;
}
.settings-container .settings-card p {
    line-height: 1.7;
}
.settings-container .settings-card form {
    margin: 0;
}
.settings-container .settings-card label {
    display: block;
    margin: 18px 0 8px;
    color: #cbd5e1;
    font-size: 13px;
    font-weight: 650;
}
.settings-container .settings-card input:not([type="file"]) {
    box-sizing: border-box;
    width: 100%;
    min-height: 46px;
    padding: 12px 14px;
    color: #f8fafc;
    background: #091321;
    border: 1px solid #33445a;
    border-radius: 10px;
    font-size: 15px;
    transition: border-color .18s ease, box-shadow .18s ease;
}
.settings-container .settings-card input[type="file"] {
    box-sizing: border-box;
    width: 100%;
    padding: 10px;
    color: #cbd5e1;
    background: #091321;
    border: 1px solid #33445a;
    border-radius: 10px;
    font-size: 14px;
}
.settings-container .settings-card input:focus {
    outline: none;
    border-color: #2dd4bf;
    box-shadow: 0 0 0 3px rgba(45, 212, 191, .14);
}
.settings-container .settings-card input[type="file"]::file-selector-button {
    margin-right: 12px;
    padding: 8px 12px;
    color: #e2e8f0;
    background: #24364c;
    border: 0;
    border-radius: 7px;
    cursor: pointer;
}
.settings-container button {
    min-height: 44px;
    margin-top: 18px;
    padding: 11px 19px;
    color: #fff;
    background: linear-gradient(135deg, #0d9488, #0f766e);
    border: 0;
    border-radius: 10px;
    font-size: 14px;
    font-weight: 700;
    cursor: pointer;
    transition: transform .18s ease, filter .18s ease, box-shadow .18s ease;
    box-shadow: 0 5px 14px rgba(13, 148, 136, .18);
}
.settings-container button:hover {
    filter: brightness(1.1);
    transform: translateY(-1px);
}
.settings-container button:disabled {
    opacity: .6;
    cursor: wait;
    transform: none;
}
.settings-container .notice {
    padding: 14px 16px;
    border-radius: 11px;
    margin: 18px 0;
    border: 1px solid transparent;
    line-height: 1.5;
}
.settings-container .notice.success {
    background: rgba(6, 78, 59, .35);
    color: #a7f3d0;
    border-color: rgba(52, 211, 153, .25);
}
.settings-container .notice.error {
    background: rgba(127, 29, 29, .3);
    color: #fecaca;
    border-color: rgba(248, 113, 113, .25);
}
.settings-container .back-link {
    margin-top: 26px;
    color: #5eead4;
    font-size: 14px;
    font-weight: 650;
}
html[data-theme="light"] .settings-container > h1 {
    color: #172033 !important;
}
html[data-theme="light"] .settings-container > p {
    color: #64748b !important;
}
html[data-theme="light"] .settings-container .settings-card {
    background: #ffffff !important;
    color: #334155 !important;
    border: 1px solid #e8edf4 !important;
    box-shadow: 0 10px 30px rgba(15, 23, 42, .055) !important;
}
html[data-theme="light"] .settings-container .settings-card h2 {
    color: #172033 !important;
}
html[data-theme="light"] .settings-container .settings-card p,
html[data-theme="light"] .settings-container .settings-card label {
    color: #526176 !important;
}
html[data-theme="light"] .settings-container .settings-card input:not([type="file"]),
html[data-theme="light"] .settings-container .settings-card input[type="file"] {
    color: #172033 !important;
    background: #f8fafc !important;
    border-color: #dce4ed !important;
}
html[data-theme="light"] .settings-container .settings-card input[type="file"]::file-selector-button {
    color: #334155;
    background: #e9eff5;
}
html[data-theme="light"] .settings-container .back-link {
    color: #0f766e !important;
}
@media (max-width: 760px) {
    .settings-container {
        max-width: 100%;
        margin: 18px auto 40px;
    }
    .settings-container > h1 {
        font-size: 28px;
    }
    .settings-container > p {
        margin-bottom: 22px;
    }
    .settings-container .settings-card {
        padding: 20px;
        margin-top: 15px;
        border-radius: 15px;
    }
    .settings-container button {
        width: 100%;
        min-height: 46px;
    }
}

</style>
    </head>
    <body>
<button class="sidebar-toggle" id="sidebarToggle" type="button" aria-label="Open navigation">&#9776;</button>
<div class="sidebar-backdrop" id="sidebarBackdrop"></div>
<nav class="sidebar" id="proofpilotSidebar" aria-label="Main navigation">
<div class="sidebar-brand">ProofPilot <span>AI</span></div>
<button class="theme-toggle" type="button" data-theme-toggle aria-label="Switch to light mode">
<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42"/></svg>
<span data-theme-label>Switch to light mode</span></button>
<div class="sidebar-label">Workspace</div>
<a href="/overview" class="{{ 'active' if request.path == '/overview' else '' }}"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12 12 4l9 8"/><path d="M5.5 10.5V20h13v-9.5"/><path d="M9 20v-6h6v6"/></svg></span><span>Overview</span></a>
<a href="/dashboard"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="5" rx="2"/><rect x="13" y="10" width="8" height="11" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/></svg></span><span>Dashboard</span></a>
<a href="/app"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 3.5h7l5 5V20a1.5 1.5 0 0 1-1.5 1.5h-10A1.5 1.5 0 0 1 6 20V5a1.5 1.5 0 0 1 1-1.5Z"/><path d="M14 3.5V9h5M12 12v6m-3-3h6"/></svg></span><span>New Decision</span></a>
<a href="/compare"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 11a8.5 8.5 0 1 1 2.2 6.2"/><path d="M3 4.5v6h6"/><path d="M12 7v5l3.5 2"/></svg></span><span>Decision History</span></a>
<a href="/memory"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="5" r="2.2"/><circle cx="5" cy="18" r="2.2"/><circle cx="19" cy="18" r="2.2"/><circle cx="12" cy="13" r="2.2"/><path d="M12 7.2v3.6M10.2 14.3l-3.4 2.4m7-2.4 3.4 2.4"/></svg></span><span>AI Decision Memory</span></a>
<a href="/insights"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 20.5h18"/><rect x="5" y="11" width="3.5" height="7" rx="1"/><rect x="10.3" y="6.5" width="3.5" height="11.5" rx="1"/><rect x="15.6" y="3" width="3.5" height="15" rx="1"/></svg></span><span>Insights</span></a>
<div class="sidebar-label">Account</div>
<a href="/profile"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="8" r="3.5"/><path d="M4.5 20a7.5 7.5 0 0 1 15 0"/></svg></span><span>Profile</span></a>
<a href="/settings" class="active" aria-current="page"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 8.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7Z"/><path d="m19.2 13.7 1.1.9-1.5 2.6-1.4-.5a7.8 7.8 0 0 1-1.8 1l-.3 1.5h-3l-.3-1.5a7.8 7.8 0 0 1-1.8-1l-1.4.5-1.5-2.6 1.1-.9a7.5 7.5 0 0 1 0-2l-1.1-.9 1.5-2.6 1.4.5a7.8 7.8 0 0 1 1.8-1l.3-1.5h3l.3 1.5a7.8 7.8 0 0 1 1.8 1l1.4-.5 1.5 2.6-1.1.9a7.5 7.5 0 0 1 0 2Z"/></svg></span><span>Settings</span></a>
<a href="/logout"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 17l5-5-5-5M15 12H3"/><path d="M12 3h6a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-6"/></svg></span><span>Logout</span></a>
</nav>


<div class="pp-brand">
    <div class="pp-brand-mark">PP</div>
    <p class="pp-brand-name">ProofPilot <span>AI</span></p>
    <div class="pp-brand-tagline">Make Better Decisions. Build Better Outcomes.</div>
</div>

        <main class="settings-container">
            <h1>Account Settings</h1>
            <p>Manage your ProofPilot AI account and security.</p>

            {% if message %}
                <div class="notice {{ message_type }}">{{ message }}</div>
            {% endif %}

            <section class="settings-card">
                <h2>Profile Photo</h2>

                <div style="display:flex; align-items:center; gap:18px; margin-bottom:20px;">
                    {% if user["profile_photo"] and profile_photo_exists(user["profile_photo"], session.get("user_id")) %}
                        <img
                            src="{{ url_for('profile_photo', filename=user['profile_photo']) }}"
                            alt="Profile photo"
                            style="width:80px;height:80px;border-radius:50%;object-fit:cover;"
                        >
                    {% else %}
                        <div style="width:80px;height:80px;border-radius:50%;background:{{ avatar_gradient(session.get('user_id')) }};display:flex;align-items:center;justify-content:center;"><svg viewBox="0 0 24 24" width="38" height="38" aria-hidden="true"><circle cx="12" cy="8" r="4" fill="white"/><path d="M4 21c0-4.4 3.6-8 8-8s8 3.6 8 8" fill="white"/></svg></div>
                    {% endif %}
                    <div>
                        <strong>{{ user["username"] }}</strong>
                        <p style="color:#94a3b8;font-size:13px;">PNG, JPG, JPEG or WEBP. Maximum 2 MB.</p>
                    </div>
                </div>

                <form method="POST" enctype="multipart/form-data">
                    <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
                    <input type="hidden" name="action" value="photo">

                    <label for="profile_photo">Choose a profile photo</label>
                    <input
                        id="profile_photo"
                        type="file"
                        name="profile_photo"
                        accept=".png,.jpg,.jpeg,.webp"
                        required
                    >

                    <button type="submit">Upload Photo</button>
                </form>

                {% if user["profile_photo"] and profile_photo_exists(user["profile_photo"], session.get("user_id")) %}
                    <form method="POST">
                        <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
                        <input type="hidden" name="action" value="remove_photo">
                        <button type="submit" style="background:#991b1b;">Remove Photo</button>
                    </form>
                {% endif %}
            </section>

            <section class="settings-card">
                <h2>Personal Information</h2>
                <form method="POST">
                    <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
                    <input type="hidden" name="action" value="profile">

                    <label for="username">Username</label>
                    <input id="username" name="username" value="{{ user['username'] }}" minlength="3" required>

                    <label for="email">Email Address</label>
                    <input id="email" type="email" name="email" value="{{ user['email'] }}" required>

                    <button type="submit">Save Changes</button>
                </form>
            </section>

            <section class="settings-card">
                <h2>Change Password</h2>
                <form method="POST">
                    <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
                    <input type="hidden" name="action" value="password">

                    <label for="current_password">Current Password</label>
                    <input id="current_password" type="password" name="current_password" required>

                    <label for="new_password">New Password</label>
                    <input id="new_password" type="password" name="new_password" minlength="8" required>

                    <label for="confirm_password">Confirm New Password</label>
                    <input id="confirm_password" type="password" name="confirm_password" minlength="8" required>

                    <button type="submit">Update Password</button>
                </form>
            </section>


            <section class="settings-card">
                <h2>Passkey &amp; Biometric Login</h2>
                <p style="color:#94a3b8;line-height:1.6;">
                    Register a passkey to sign in using Windows Hello, Face ID,
                    Touch ID, or another supported device authenticator.
                    Your biometric data stays on your device.
                </p>
                <button type="button" id="addPasskeyButton" onclick="registerPasskey()">
                    Add Passkey
                </button>
                <div id="passkeyStatus" role="status"
                     style="margin-top:15px;color:#94a3b8;"></div>
            </section>

            <script>
            const passkeyCsrfToken = {{ csrf_token|tojson }};

            function base64urlToBytes(value) {
                const padded = value.replace(/-/g, "+").replace(/_/g, "/")
                    + "=".repeat((4 - value.length % 4) % 4);
                const binary = atob(padded);
                return Uint8Array.from(binary, c => c.charCodeAt(0));
            }

            async function registerPasskey() {
                const button = document.getElementById("addPasskeyButton");
                const status = document.getElementById("passkeyStatus");

                if (!window.PublicKeyCredential || !navigator.credentials) {
                    status.textContent = "Passkeys are not supported by this browser.";
                    return;
                }

                button.disabled = true;
                status.textContent = "Preparing passkey registration...";

                try {
                    const response = await fetch("/passkey/register/options", {
                        method: "POST",
                        headers: {"Content-Type": "application/json"},
                        body: JSON.stringify({csrf_token: passkeyCsrfToken})
                    });
                    const data = await response.json();

                    if (!response.ok) {
                        throw new Error(data.error || "Could not prepare registration.");
                    }

                    const publicKey = typeof data.options === "string" ? JSON.parse(data.options) : data.options;
                    publicKey.challenge = base64urlToBytes(publicKey.challenge);
                    publicKey.user.id = base64urlToBytes(publicKey.user.id);

                    if (publicKey.excludeCredentials) {
                        publicKey.excludeCredentials = publicKey.excludeCredentials.map(item => ({
                            ...item, id: base64urlToBytes(item.id)
                        }));
                    }

                    status.textContent = "Complete verification on your device...";
                    const credential = await navigator.credentials.create({publicKey});
                    const credentialData = credential.toJSON();

                    if (credential.response.getTransports) {
                        credentialData.response.transports = credential.response.getTransports();
                    }

                    const verifyResponse = await fetch("/passkey/register/verify", {
                        method: "POST",
                        headers: {"Content-Type": "application/json"},
                        body: JSON.stringify({
                            csrf_token: passkeyCsrfToken,
                            credential: credentialData
                        })
                    });
                    const verifyData = await verifyResponse.json();

                    if (!verifyResponse.ok) {
                        throw new Error(verifyData.error || "Passkey registration failed.");
                    }

                    status.textContent = "Passkey registered successfully!";
                } catch (error) {
                    status.textContent = error.name === "NotAllowedError"
                        ? "Registration was cancelled or timed out."
                        : error.message;
                } finally {
                    button.disabled = false;
                }
            }
            </script>
            <a class="back-link" href="/app">Back to Dashboard</a>
        </main>

<script>
(function () {
    const sidebar = document.getElementById('proofpilotSidebar');
    const toggle = document.getElementById('sidebarToggle');
    const backdrop = document.getElementById('sidebarBackdrop');
    const themeButtons = document.querySelectorAll('[data-theme-toggle]');

    function applyTheme(theme) {
        if (theme !== 'dark' && theme !== 'light' && theme !== 'purple') theme = 'dark';
        document.documentElement.dataset.theme = theme;
        try { localStorage.setItem('proofpilot-theme', theme); } catch (e) {}
        themeButtons.forEach(function (button) {
            const label = theme === 'dark' ? 'Switch to light mode' : theme === 'light' ? 'Switch to purple mode' : 'Switch to dark mode';
            const text = button.querySelector('[data-theme-label]');
            if (text) text.textContent = label;
            button.setAttribute('aria-label', label);
        });
    }

    let savedTheme = 'dark';
    try { savedTheme = localStorage.getItem('proofpilot-theme') || 'dark'; } catch (e) {}
    applyTheme(savedTheme);

    themeButtons.forEach(function (button) {
        button.addEventListener('click', function () {
            applyTheme(({dark:'light',light:'purple',purple:'dark'})[document.documentElement.dataset.theme || 'dark']);
        });
    });

    function closeMenu() {
        if (sidebar) sidebar.classList.remove('open');
        if (backdrop) backdrop.classList.remove('open');
    }

    if (toggle && sidebar && backdrop) {
        toggle.addEventListener('click', function () {
            sidebar.classList.toggle('open');
            backdrop.classList.toggle('open');
        });
        backdrop.addEventListener('click', closeMenu);
        sidebar.querySelectorAll('a').forEach(function (link) {
            link.addEventListener('click', closeMenu);
        });
    }
})();
</script>

<script src="{{ url_for('static', filename='proofpilot-sidebar.js') }}"></script></body>
    </html>
    """,
    user=user,
    message=message,
    message_type=message_type,
    csrf_token=session["auth_csrf_token"])

@app.route("/profile")
@login_required
def profile():
    with sqlite3.connect(DATABASE) as conn:
        conn.row_factory = sqlite3.Row
        user = conn.execute(
            "SELECT username, email, created_at, profile_photo FROM users WHERE id = ?",
            (session["user_id"],)
        ).fetchone()

    if user is None:
        session.clear()
        return redirect(url_for("login"))

    return render_template_string("""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>My Profile | ProofPilot AI</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='proofpilot-theme.css') }}">
        <style>
            body {
                margin: 0;
                padding: 30px;
                background: #020617;
                color: #e2e8f0;
                font-family: Arial, sans-serif;
            }
            .profile-container {
                max-width: 650px;
                margin: 40px auto;
                padding: 32px;
                background: #0f172a;
                border: 1px solid #334155;
                border-radius: 16px;
            }
            h1 { margin-top: 0; color: #38bdf8; }
            .profile-heading {
                display: flex;
                align-items: center;
                gap: 18px;
                margin: 25px 0;
            }
            .avatar {
                width: 68px;
                height: 68px;
                display: flex;
                align-items: center;
                justify-content: center;
                border-radius: 50%;
                background: #0284c7;
                color: white;
                font-size: 28px;
                font-weight: bold;
            }
            .username { font-size: 22px; font-weight: bold; }
            .profile-field {
                padding: 17px 0;
                border-top: 1px solid #334155;
            }
            .field-label {
                display: block;
                margin-bottom: 7px;
                color: #94a3b8;
                font-size: 13px;
            }
            .field-value {
                color: #f8fafc;
                overflow-wrap: anywhere;
            }
            .back-link {
                display: inline-block;
                margin-top: 25px;
                padding: 11px 18px;
                border-radius: 8px;
                background: #0284c7;
                color: white;
                text-decoration: none;
                font-weight: bold;
            }
            .back-link:hover { background: #0369a1; }

/* ProofPilot AI shared page branding */
.pp-brand {
    text-align: center;
    margin: 0 auto 25px;
    padding: 8px 0 4px;
}
.pp-brand-mark {
    width: 54px;
    height: 54px;
    margin: 0 auto 10px;
    border: 2px solid #2dd4bf;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #2dd4bf;
    font-size: 21px;
    font-weight: 800;
    box-shadow: 0 0 18px rgba(45,212,191,.22);
    animation: ppBrandPulse 3s ease-in-out infinite;
}
.pp-brand-name {
    margin: 0;
    color: #f1f5f9;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: .3px;
}
.pp-brand-name span {
    color: #2dd4bf;
}
.pp-brand-tagline {
    margin-top: 6px;
    color: #94a3b8;
    font-size: 12px;
    letter-spacing: .5px;
}
@keyframes ppBrandPulse {
    0%, 100% {
        box-shadow: 0 0 12px rgba(45,212,191,.16);
    }
    50% {
        box-shadow: 0 0 24px rgba(45,212,191,.38);
    }
}
@media (prefers-reduced-motion: reduce) {
    .pp-brand-mark {
        animation: none;
    }
}

@media (max-width: 600px) {
    body { padding: 16px; }
    .pp-brand { margin-bottom: 12px; }
    .profile-container {
        margin: 16px auto;
        padding: 22px;
        width: 100%;
        box-sizing: border-box;
    }
    .profile-heading { gap: 12px; }
    .username { font-size: 19px; overflow-wrap: anywhere; }
    .avatar { flex-shrink: 0; }
    .back-link { box-sizing: border-box; max-width: 100%; }
}

/* Shared ProofPilot navigation */
body {
    padding-left: 285px !important;
}
.pp-brand {
    display: none !important;
}
.sidebar {
    position: fixed;
    top: 0;
    left: 0;
    bottom: 0;
    width: 260px;
    padding: 28px 18px;
    background: #101c2d;
    border-right: 1px solid #26394d;
    z-index: 1000;
    overflow-y: auto;
}
.sidebar-brand {
    color: #f1f5f9;
    font-size: 22px;
    font-weight: 800;
    margin: 0 0 30px 8px;
}
.sidebar-brand span { color: #2dd4bf; }
.sidebar-label {
    margin: 24px 10px 10px;
    color: #718096;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}
.sidebar a {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 11px;
    margin: 4px 0;
    border-radius: 10px;
    color: #a8b6c8;
    text-decoration: none;
    font-size: 13px;
    font-weight: 600;
    transition: background .18s ease, color .18s ease;
}
.sidebar a:hover,
.sidebar a.active {
    color: #5eead4;
    background: rgba(45, 212, 191, .12);
}
.nav-badge {
    width: 32px;
    height: 32px;
    flex: 0 0 32px;
    display: grid;
    place-items: center;
    border-radius: 9px;
    background: #1b2b40;
    border: 1px solid #2b4057;
    color: #a8c1d4;
}
.nav-badge svg {
    width: 17px;
    height: 17px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.7;
    stroke-linecap: round;
    stroke-linejoin: round;
}
.sidebar a.active .nav-badge {
    color: #5eead4;
    background: rgba(45, 212, 191, .13);
    border-color: rgba(45, 212, 191, .28);
}
.theme-toggle {
    width: 100%;
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 0 0 22px;
    padding: 11px 12px;
    border: 1px solid #2b4057;
    border-radius: 10px;
    background: #17263a;
    color: #dbe7f2;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
}
.theme-toggle svg {
    width: 17px;
    height: 17px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.8;
}
.sidebar-toggle {
    display: none;
    position: fixed;
    top: 14px;
    left: 14px;
    z-index: 1102;
    width: 44px;
    height: 44px;
    border: 1px solid #2b4057;
    border-radius: 12px;
    background: #101c2d;
    color: #e2e8f0;
    font-size: 22px;
    cursor: pointer;
}
.sidebar-backdrop { display: none; }
@media (max-width: 760px) {
    body {
        padding: 78px 14px 24px !important;
    }
    .sidebar {
        width: 270px;
        transform: translateX(-105%);
        transition: transform .24s ease;
        z-index: 1101;
    }
    .sidebar.open { transform: translateX(0); }
    .sidebar-toggle { display: block; }
    .sidebar-backdrop.show {
        display: block;
        position: fixed;
        inset: 0;
        z-index: 1100;
        background: rgba(2, 6, 23, .65);
    }
}

/* Shared ProofPilot light theme */
html[data-theme="light"] body {
    background: #f4f7fb !important;
    color: #172033 !important;
}
html[data-theme="light"] .sidebar {
    background: #ffffff !important;
    border-right-color: #e2e8f0 !important;
    box-shadow: 4px 0 22px rgba(15, 23, 42, .05);
}
html[data-theme="light"] .sidebar-brand,
html[data-theme="light"] h1,
html[data-theme="light"] .settings-card h2 {
    color: #172033 !important;
}
html[data-theme="light"] .sidebar a { color: #475569 !important; }
html[data-theme="light"] .sidebar a:hover,
html[data-theme="light"] .sidebar a.active {
    color: #0f766e !important;
    background: #e6f7f4 !important;
}
html[data-theme="light"] .nav-badge {
    background: #f1f5f9 !important;
    border-color: #dbe3ec !important;
    color: #475569 !important;
}
html[data-theme="light"] .theme-toggle {
    background: #f1f5f9 !important;
    color: #334155 !important;
    border-color: #dbe3ec !important;
}
html[data-theme="light"] .sidebar-toggle {
    background: #ffffff !important;
    color: #172033 !important;
    border-color: #dbe3ec !important;
}
html[data-theme="light"] .settings-card,
html[data-theme="light"] .profile-container,
html[data-theme="light"] .panel,
html[data-theme="light"] .card,
html[data-theme="light"] .memory-stat-card,
html[data-theme="light"] .memory-stat-panel,
html[data-theme="light"] .memory-timeline-panel,
html[data-theme="light"] .sorting-panel,
html[data-theme="light"] .live-insight-panel {
    background: #ffffff !important;
    color: #334155 !important;
    border-color: #e2e8f0 !important;
    box-shadow: 0 8px 24px rgba(15, 23, 42, .05) !important;
}
html[data-theme="light"] label,
html[data-theme="light"] p,
html[data-theme="light"] .field-label,
html[data-theme="light"] .field-value,
html[data-theme="light"] .sorting-description {
    color: #475569;
}
html[data-theme="light"] input,
html[data-theme="light"] select,
html[data-theme="light"] textarea {
    background: #ffffff !important;
    color: #172033 !important;
    border-color: #cbd5e1 !important;
}
html[data-theme="light"] a { color: #0f766e; }


/* =========================================
   PROOFPILOT CLEAN WHITE LIGHT MODE
   ========================================= */

html[data-theme="light"],
html[data-theme="light"] body {
    background: #ffffff !important;
    color: #171717 !important;
}

/* Main application surfaces */
html[data-theme="light"] main,
html[data-theme="light"] .main-content,
html[data-theme="light"] .container,
html[data-theme="light"] .content {
    background: #ffffff !important;
    color: #171717 !important;
}

/* Sidebar and navigation */
html[data-theme="light"] .sidebar {
    background: #ffffff !important;
    border-right-color: #e5e5e5 !important;
    box-shadow: none !important;
}

html[data-theme="light"] .sidebar a {
    color: #404040 !important;
}

html[data-theme="light"] .sidebar a:hover,
html[data-theme="light"] .sidebar a.active {
    background: #f5f5f5 !important;
    color: #171717 !important;
}

/* Headings */
html[data-theme="light"] h1,
html[data-theme="light"] h2,
html[data-theme="light"] h3,
html[data-theme="light"] h4,
html[data-theme="light"] h5,
html[data-theme="light"] h6,
html[data-theme="light"] strong {
    color: #171717 !important;
}

/* Normal text */
html[data-theme="light"] p,
html[data-theme="light"] li,
html[data-theme="light"] label,
html[data-theme="light"] .field-label,
html[data-theme="light"] .field-value,
html[data-theme="light"] .sorting-description {
    color: #444444 !important;
}

/* Cards, panels and content containers */
html[data-theme="light"] .card,
html[data-theme="light"] .panel,
html[data-theme="light"] .chart-card,
html[data-theme="light"] .settings-card,
html[data-theme="light"] .profile-container,
html[data-theme="light"] .memory-stat-card,
html[data-theme="light"] .memory-stat-panel,
html[data-theme="light"] .memory-timeline-panel,
html[data-theme="light"] .sorting-panel,
html[data-theme="light"] .live-insight-panel,
html[data-theme="light"] .decision-composer,
html[data-theme="light"] .score-summary {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04) !important;
}

/* Form controls */
html[data-theme="light"] input,
html[data-theme="light"] textarea,
html[data-theme="light"] select {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #d4d4d4 !important;
}

html[data-theme="light"] input::placeholder,
html[data-theme="light"] textarea::placeholder {
    color: #888888 !important;
}

/* Small controls */
html[data-theme="light"] .theme-toggle,
html[data-theme="light"] .sidebar-toggle,
html[data-theme="light"] .composer-icon-button,
html[data-theme="light"] .composer-preview {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
}

/* Analysis and code surfaces */
html[data-theme="light"] .analysis,
html[data-theme="light"] .analysis p,
html[data-theme="light"] .analysis li {
    color: #333333 !important;
}

html[data-theme="light"] .analysis code,
html[data-theme="light"] .analysis blockquote {
    background: #f5f5f5 !important;
    color: #222222 !important;
}

/* Mobile dashboard */
html[data-theme="light"] .dashboard-mobile-header {
    background: #ffffff !important;
    border-bottom-color: #e5e5e5 !important;
}

html[data-theme="light"] .dashboard-mobile-avatar-initial {
    background: #f5f5f5 !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
}


/* PROOFPILOT ACCOUNT PAGE REFRESH ? PROFILE */
.profile-container {
    box-sizing: border-box;
    width: 100%;
    max-width: 720px;
    margin: 30px auto 64px;
    padding: 34px;
    background: linear-gradient(145deg, #111f33, #0d1728);
    border: 1px solid rgba(148, 163, 184, .16);
    border-radius: 20px;
    box-shadow: 0 14px 36px rgba(0, 0, 0, .16);
}
.profile-container > h1 {
    margin: 0;
    color: #f8fafc;
    font-size: clamp(28px, 4vw, 36px);
    font-weight: 800;
    letter-spacing: -1px;
}
.profile-container > p {
    color: #94a3b8;
    line-height: 1.7;
}
.profile-container .profile-heading {
    gap: 18px;
    margin: 26px 0 28px;
    padding: 20px;
    background: rgba(148, 163, 184, .055);
    border: 1px solid rgba(148, 163, 184, .12);
    border-radius: 15px;
}
.profile-container .avatar {
    width: 76px;
    height: 76px;
    flex: 0 0 76px;
    background: linear-gradient(135deg, #0d9488, #0369a1);
    box-shadow: 0 7px 18px rgba(3, 105, 161, .2);
}
.profile-container .username {
    color: #f8fafc;
    font-size: 22px;
    font-weight: 750;
    letter-spacing: -.35px;
}
.profile-container .profile-field {
    margin: 11px 0;
    padding: 16px 18px;
    background: rgba(148, 163, 184, .055);
    border: 1px solid rgba(148, 163, 184, .13);
    border-radius: 12px;
}
.profile-container .field-label {
    margin-bottom: 7px;
    color: #94a3b8;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: .45px;
    text-transform: uppercase;
}
.profile-container .field-value {
    color: #f1f5f9;
    font-size: 15px;
    line-height: 1.6;
}
.profile-container .back-link {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-height: 44px;
    margin-top: 24px;
    padding: 0 19px;
    color: #fff;
    background: linear-gradient(135deg, #0d9488, #0f766e);
    border-radius: 10px;
    font-size: 14px;
    font-weight: 700;
    text-decoration: none;
    box-shadow: 0 5px 14px rgba(13, 148, 136, .18);
    transition: transform .18s ease, filter .18s ease;
}
.profile-container .back-link:hover {
    color: #fff;
    filter: brightness(1.1);
    transform: translateY(-1px);
}
html[data-theme="light"] .profile-container {
    background: #ffffff !important;
    color: #334155 !important;
    border: 1px solid #e8edf4 !important;
    box-shadow: 0 10px 30px rgba(15, 23, 42, .055) !important;
}
html[data-theme="light"] .profile-container > h1 {
    color: #172033 !important;
}
html[data-theme="light"] .profile-container > p {
    color: #64748b !important;
}
html[data-theme="light"] .profile-container .profile-heading {
    background: #f8fafc !important;
    border-color: #e8edf4 !important;
}
html[data-theme="light"] .profile-container .username,
html[data-theme="light"] .profile-container .field-value {
    color: #172033 !important;
}
html[data-theme="light"] .profile-container .profile-field {
    background: #f8fafc !important;
    border: 1px solid #e8edf4 !important;
}
html[data-theme="light"] .profile-container .field-label {
    color: #64748b !important;
}
@media (max-width: 760px) {
    .profile-container {
        max-width: 100%;
        margin: 18px auto 40px;
        padding: 22px;
        border-radius: 16px;
    }
    .profile-container .profile-heading {
        gap: 13px;
        padding: 16px;
        margin: 22px 0;
    }
    .profile-container .avatar {
        width: 64px;
        height: 64px;
        flex-basis: 64px;
    }
    .profile-container .username {
        font-size: 19px;
        overflow-wrap: anywhere;
    }
    .profile-container .profile-field {
        padding: 14px 15px;
    }
    .profile-container .back-link {
        box-sizing: border-box;
        width: 100%;
    }
}

</style>
    </head>
    <body>
<button class="sidebar-toggle" id="sidebarToggle" type="button" aria-label="Open navigation">&#9776;</button>
<div class="sidebar-backdrop" id="sidebarBackdrop"></div>
<nav class="sidebar" id="proofpilotSidebar" aria-label="Main navigation">
<div class="sidebar-brand">ProofPilot <span>AI</span></div>
<button class="theme-toggle" type="button" data-theme-toggle aria-label="Switch to light mode">
<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42"/></svg>
<span data-theme-label>Switch to light mode</span></button>
<div class="sidebar-label">Workspace</div>
<a href="/overview" class="{{ 'active' if request.path == '/overview' else '' }}"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12 12 4l9 8"/><path d="M5.5 10.5V20h13v-9.5"/><path d="M9 20v-6h6v6"/></svg></span><span>Overview</span></a>
<a href="/dashboard"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="5" rx="2"/><rect x="13" y="10" width="8" height="11" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/></svg></span><span>Dashboard</span></a>
<a href="/app"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 3.5h7l5 5V20a1.5 1.5 0 0 1-1.5 1.5h-10A1.5 1.5 0 0 1 6 20V5a1.5 1.5 0 0 1 1-1.5Z"/><path d="M14 3.5V9h5M12 12v6m-3-3h6"/></svg></span><span>New Decision</span></a>
<a href="/compare"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 11a8.5 8.5 0 1 1 2.2 6.2"/><path d="M3 4.5v6h6"/><path d="M12 7v5l3.5 2"/></svg></span><span>Decision History</span></a>
<a href="/memory"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="5" r="2.2"/><circle cx="5" cy="18" r="2.2"/><circle cx="19" cy="18" r="2.2"/><circle cx="12" cy="13" r="2.2"/><path d="M12 7.2v3.6M10.2 14.3l-3.4 2.4m7-2.4 3.4 2.4"/></svg></span><span>AI Decision Memory</span></a>
<a href="/insights"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 20.5h18"/><rect x="5" y="11" width="3.5" height="7" rx="1"/><rect x="10.3" y="6.5" width="3.5" height="11.5" rx="1"/><rect x="15.6" y="3" width="3.5" height="15" rx="1"/></svg></span><span>Insights</span></a>
<div class="sidebar-label">Account</div>
<a href="/profile" class="active" aria-current="page"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="8" r="3.5"/><path d="M4.5 20a7.5 7.5 0 0 1 15 0"/></svg></span><span>Profile</span></a>
<a href="/settings"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 8.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7Z"/><path d="m19.2 13.7 1.1.9-1.5 2.6-1.4-.5a7.8 7.8 0 0 1-1.8 1l-.3 1.5h-3l-.3-1.5a7.8 7.8 0 0 1-1.8-1l-1.4.5-1.5-2.6 1.1-.9a7.5 7.5 0 0 1 0-2l-1.1-.9 1.5-2.6 1.4.5a7.8 7.8 0 0 1 1.8-1l.3-1.5h3l.3 1.5a7.8 7.8 0 0 1 1.8 1l1.4-.5 1.5 2.6-1.1.9a7.5 7.5 0 0 1 0 2Z"/></svg></span><span>Settings</span></a>
<a href="/logout"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 17l5-5-5-5M15 12H3"/><path d="M12 3h6a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-6"/></svg></span><span>Logout</span></a>
</nav>


<div class="pp-brand">
    <div class="pp-brand-mark">PP</div>
    <p class="pp-brand-name">ProofPilot <span>AI</span></p>
    <div class="pp-brand-tagline">Make Better Decisions. Build Better Outcomes.</div>
</div>

        <main class="profile-container">
            <h1>My Profile</h1>
            <p>View your ProofPilot AI account information.</p>
            <div class="profile-heading">
                {% if user["profile_photo"] %}
                    <img
                        class="avatar"
                        src="{{ url_for('profile_photo', filename=user['profile_photo']) }}"
                        alt="Profile photo"
                        style="object-fit:cover;"
                    >
                {% else %}
                    <div class="avatar" style="background: {{ avatar_gradient(session.get('user_id')) }};"><svg viewBox="0 0 24 24" width="38" height="38" aria-hidden="true"><circle cx="12" cy="8" r="4" fill="white"/><path d="M4 21c0-4.4 3.6-8 8-8s8 3.6 8 8" fill="white"/></svg></div>
                {% endif %}
                <div class="username">{{ user["username"] }}</div>
            </div>
            <div class="profile-field">
                <span class="field-label">USERNAME</span>
                <span class="field-value">{{ user["username"] }}</span>
            </div>
            <div class="profile-field">
                <span class="field-label">EMAIL ADDRESS</span>
                <span class="field-value">{{ user["email"] }}</span>
            </div>
            <div class="profile-field">
                <span class="field-label">ACCOUNT CREATED</span>
                <span class="field-value">{{ user["created_at"] }}</span>
            </div>
            <a class="back-link" href="/app">Back to Dashboard</a>
        </main>

<script>
(function () {
    const sidebar = document.getElementById('proofpilotSidebar');
    const toggle = document.getElementById('sidebarToggle');
    const backdrop = document.getElementById('sidebarBackdrop');
    const themeButtons = document.querySelectorAll('[data-theme-toggle]');

    function applyTheme(theme) {
        if (theme !== 'dark' && theme !== 'light' && theme !== 'purple') theme = 'dark';
        document.documentElement.dataset.theme = theme;
        try { localStorage.setItem('proofpilot-theme', theme); } catch (e) {}
        themeButtons.forEach(function (button) {
            const label = theme === 'dark' ? 'Switch to light mode' : theme === 'light' ? 'Switch to purple mode' : 'Switch to dark mode';
            const text = button.querySelector('[data-theme-label]');
            if (text) text.textContent = label;
            button.setAttribute('aria-label', label);
        });
    }

    let savedTheme = 'dark';
    try { savedTheme = localStorage.getItem('proofpilot-theme') || 'dark'; } catch (e) {}
    applyTheme(savedTheme);

    themeButtons.forEach(function (button) {
        button.addEventListener('click', function () {
            applyTheme(({dark:'light',light:'purple',purple:'dark'})[document.documentElement.dataset.theme || 'dark']);
        });
    });

    function closeMenu() {
        if (sidebar) sidebar.classList.remove('open');
        if (backdrop) backdrop.classList.remove('open');
    }

    if (toggle && sidebar && backdrop) {
        toggle.addEventListener('click', function () {
            sidebar.classList.toggle('open');
            backdrop.classList.toggle('open');
        });
        backdrop.addEventListener('click', closeMenu);
        sidebar.querySelectorAll('a').forEach(function (link) {
            link.addEventListener('click', closeMenu);
        });
    }
})();
</script>

<script src="{{ url_for('static', filename='proofpilot-sidebar.js') }}"></script></body>
    </html>
    """, user=user)

@app.route("/compare", methods=["GET", "POST"])
@login_required
def compare():
    history = get_history(session["user_id"])
    comparison = ""
    error = ""

    if request.method == "POST":
        try:
            first_id = int(request.form.get("first_id", ""))
            second_id = int(request.form.get("second_id", ""))

            if first_id == second_id:
                error = "Please select two different decisions."
            else:
                with sqlite3.connect(DATABASE) as conn:
                    first = conn.execute(
                        "SELECT decision, analysis FROM decision_history WHERE id = ? AND user_id = ?",
                        (first_id, session["user_id"])
                    ).fetchone()

                    second = conn.execute(
                        "SELECT decision, analysis FROM decision_history WHERE id = ? AND user_id = ?",
                        (second_id, session["user_id"])
                    ).fetchone()

                if not first or not second:
                    error = "One or both saved decisions could not be found."

                elif not os.environ.get("SERV_API_KEY"):
                    error = "SERV API key is missing."

                else:
                    client = OpenAI(
                        base_url="https://inference-api.openserv.ai/v1",
                        api_key=os.environ.get("SERV_API_KEY")
                    )

                    response = client.chat.completions.create(
                        model="gpt-5.4-mini",
                        messages=[
                            {
                                "role": "system",
                                "content": "You are ProofPilot AI. Compare two decisions objectively using only the supplied reports. Identify differences in decision quality, evidence, benefits, risks, uncertainties, and recommendations. Do not invent facts. Explain which decision has the stronger foundation and why. Do not assume a higher score guarantees success."
                            },
                            {
                                "role": "user",
                                "content": (
                                    "Compare these two saved decisions.\n\n"
                                    "DECISION A:\n" + first[0] +
                                    "\n\nREPORT A:\n" + first[1] +
                                    "\n\nDECISION B:\n" + second[0] +
                                    "\n\nREPORT B:\n" + second[1]
                                )
                            }
                        ]
                    )

                    comparison = response.choices[0].message.content

        except ValueError:
            error = "Please select two valid saved decisions."
        except Exception as e:
            print("DECISION COMPARISON ERROR:", repr(e))
            error = "Comparison failed: " + str(e)

    return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>ProofPilot Decision Comparison</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='proofpilot-theme.css') }}">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
                * {
                    box-sizing: border-box;
                }

                body {
                    background: radial-gradient(ellipse at top, #1e3a5f 0%, #0f172a 55%, #080f1e 100%);
                    color: #f8fafc;
                    font-family: Arial, sans-serif;
                    padding: 40px 20px;
                    margin: 0;
                    min-height: 100vh;
                }

                .container {
                    max-width: 900px;
                    margin: 0 auto;
                }

                h1 {
                    font-size: 32px;
                    font-weight: 700;
                    letter-spacing: -0.8px;
                    margin-bottom: 10px;
                }

                .container > p {
                    color: #94a3b8;
                    line-height: 1.7;
                    margin-bottom: 28px;
                }

                .panel {
                    background: linear-gradient(145deg, #1e293b, #172338);
                    border: 1px solid #334155;
                    padding: 30px;
                    border-radius: 16px;
                    margin: 24px 0;
                    box-shadow: 0 15px 40px rgba(0, 0, 0, 0.2);
                }

                label {
                    display: block;
                    color: #cbd5e1;
                    font-size: 14px;
                    font-weight: 600;
                    margin: 18px 0 9px;
                }

                select {
                    width: 100%;
                    padding: 14px 15px;
                    margin: 0 0 12px;
                    border-radius: 9px;
                    border: 1px solid #475569;
                    background: #0f172a;
                    color: #f8fafc;
                    font-size: 15px;
                    outline: none;
                }

                select:focus {
                    border-color: #38bdf8;
                    box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.12);
                }

                button {
                    width: 100%;
                    padding: 14px 18px;
                    margin: 20px 0 0;
                    border-radius: 9px;
                    border: 1px solid #3b82f6;
                    background: linear-gradient(135deg, #2563eb, #0284c7);
                    color: white;
                    font-size: 15px;
                    font-weight: 700;
                    cursor: pointer;
                    transition: transform 0.2s, box-shadow 0.2s;
                }

                button:hover {
                    transform: translateY(-2px);
                    box-shadow: 0 8px 22px rgba(37, 99, 235, 0.3);
                }

                .panel h2 {
                    margin-top: 0;
                    font-size: 22px;
                }

                .comparison {
                    white-space: normal;
                    line-height: 1.6;
                    color: #cbd5e1;
                    font-size: 15px;
                    background: #0f172a;
                    border: 1px solid #334155;
                    border-radius: 10px;
                    padding: 22px;
                    margin-top: 18px;
                    overflow-wrap: anywhere;
                }

                .comparison p {
                    margin: 0 0 12px;
                    line-height: 1.6;
                }

                .comparison h2,
                .comparison h3,
                .comparison h4 {
                    color: #2dd4bf;
                    line-height: 1.35;
                    margin: 20px 0 9px;
                }

                .comparison ul,
                .comparison ol {
                    margin: 7px 0 14px;
                    padding-left: 25px;
                }

                .comparison li {
                    margin-bottom: 5px;
                    line-height: 1.5;
                }

                .comparison blockquote {
                    margin: 12px 0;
                    padding: 10px 14px;
                    border-left: 3px solid #2dd4bf;
                    background: #142235;
                    border-radius: 6px;
                }

                .error {
                    color: #fca5a5;
                    background: rgba(127, 29, 29, 0.2);
                    border: 1px solid #7f1d1d;
                    border-radius: 9px;
                    padding: 14px;
                }

                a {
                    color: #38bdf8;
                    text-decoration: none;
                }

                a:hover {
                    color: #7dd3fc;
                    text-decoration: underline;
                }

                @media (max-width: 600px) {
    body { padding: 18px 14px; overflow-x: hidden; }
    h1 { font-size: 25px; line-height: 1.25; }
    .panel { padding: 18px; margin: 18px 0; }
    select, button { font-size: 16px; min-height: 46px; }
    .comparison { padding: 16px; font-size: 14px; }
    .comparison ul, .comparison ol { padding-left: 20px; }
    .pp-brand-name { font-size: 21px; }
}

                @media print {
                    body {
                        background: white;
                        color: black;
                    }

                    .panel {
                        background: white;
                        color: black;
                        border: 1px solid #ddd;
                        box-shadow: none;
                    }

                    button, form, .container > p:last-child {
                        display: none;
                    }

                    .comparison {
                        background: white;
                        color: black;
                        border: 1px solid #ddd;
                    }
                }

/* ProofPilot AI shared page branding */
.pp-brand {
    text-align: center;
    margin: 0 auto 25px;
    padding: 8px 0 4px;
}
.pp-brand-mark {
    width: 54px;
    height: 54px;
    margin: 0 auto 10px;
    border: 2px solid #2dd4bf;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #2dd4bf;
    font-size: 21px;
    font-weight: 800;
    box-shadow: 0 0 18px rgba(45,212,191,.22);
    animation: ppBrandPulse 3s ease-in-out infinite;
}
.pp-brand-name {
    margin: 0;
    color: #f1f5f9;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: .3px;
}
.pp-brand-name span {
    color: #2dd4bf;
}
.pp-brand-tagline {
    margin-top: 6px;
    color: #94a3b8;
    font-size: 12px;
    letter-spacing: .5px;
}
@keyframes ppBrandPulse {
    0%, 100% {
        box-shadow: 0 0 12px rgba(45,212,191,.16);
    }
    50% {
        box-shadow: 0 0 24px rgba(45,212,191,.38);
    }
}
@media (prefers-reduced-motion: reduce) {
    .pp-brand-mark {
        animation: none;
    }
}


/* Shared ProofPilot navigation */
body {
    padding-left: 285px !important;
}
.pp-brand {
    display: none !important;
}
.sidebar {
    position: fixed;
    top: 0;
    left: 0;
    bottom: 0;
    width: 260px;
    padding: 28px 18px;
    background: #101c2d;
    border-right: 1px solid #26394d;
    z-index: 1000;
    overflow-y: auto;
}
.sidebar-brand {
    color: #f1f5f9;
    font-size: 22px;
    font-weight: 800;
    margin: 0 0 30px 8px;
}
.sidebar-brand span { color: #2dd4bf; }
.sidebar-label {
    margin: 24px 10px 10px;
    color: #718096;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}
.sidebar a {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 11px;
    margin: 4px 0;
    border-radius: 10px;
    color: #a8b6c8;
    text-decoration: none;
    font-size: 13px;
    font-weight: 600;
    transition: background .18s ease, color .18s ease;
}
.sidebar a:hover,
.sidebar a.active {
    color: #5eead4;
    background: rgba(45, 212, 191, .12);
}
.nav-badge {
    width: 32px;
    height: 32px;
    flex: 0 0 32px;
    display: grid;
    place-items: center;
    border-radius: 9px;
    background: #1b2b40;
    border: 1px solid #2b4057;
    color: #a8c1d4;
}
.nav-badge svg {
    width: 17px;
    height: 17px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.7;
    stroke-linecap: round;
    stroke-linejoin: round;
}
.sidebar a.active .nav-badge {
    color: #5eead4;
    background: rgba(45, 212, 191, .13);
    border-color: rgba(45, 212, 191, .28);
}
.theme-toggle {
    width: 100%;
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 0 0 22px;
    padding: 11px 12px;
    border: 1px solid #2b4057;
    border-radius: 10px;
    background: #17263a;
    color: #dbe7f2;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
}
.theme-toggle svg {
    width: 17px;
    height: 17px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.8;
}
.sidebar-toggle {
    display: none;
    position: fixed;
    top: 14px;
    left: 14px;
    z-index: 1102;
    width: 44px;
    height: 44px;
    border: 1px solid #2b4057;
    border-radius: 12px;
    background: #101c2d;
    color: #e2e8f0;
    font-size: 22px;
    cursor: pointer;
}
.sidebar-backdrop { display: none; }
@media (max-width: 760px) {
    body {
        padding: 78px 14px 24px !important;
    }
    .sidebar {
        width: 270px;
        transform: translateX(-105%);
        transition: transform .24s ease;
        z-index: 1101;
    }
    .sidebar.open { transform: translateX(0); }
    .sidebar-toggle { display: block; }
    .sidebar-backdrop.show {
        display: block;
        position: fixed;
        inset: 0;
        z-index: 1100;
        background: rgba(2, 6, 23, .65);
    }
}

/* Shared ProofPilot light theme */
html[data-theme="light"] body {
    background: #f4f7fb !important;
    color: #172033 !important;
}
html[data-theme="light"] .sidebar {
    background: #ffffff !important;
    border-right-color: #e2e8f0 !important;
    box-shadow: 4px 0 22px rgba(15, 23, 42, .05);
}
html[data-theme="light"] .sidebar-brand,
html[data-theme="light"] h1,
html[data-theme="light"] .settings-card h2 {
    color: #172033 !important;
}
html[data-theme="light"] .sidebar a { color: #475569 !important; }
html[data-theme="light"] .sidebar a:hover,
html[data-theme="light"] .sidebar a.active {
    color: #0f766e !important;
    background: #e6f7f4 !important;
}
html[data-theme="light"] .nav-badge {
    background: #f1f5f9 !important;
    border-color: #dbe3ec !important;
    color: #475569 !important;
}
html[data-theme="light"] .theme-toggle {
    background: #f1f5f9 !important;
    color: #334155 !important;
    border-color: #dbe3ec !important;
}
html[data-theme="light"] .sidebar-toggle {
    background: #ffffff !important;
    color: #172033 !important;
    border-color: #dbe3ec !important;
}
html[data-theme="light"] .settings-card,
html[data-theme="light"] .profile-container,
html[data-theme="light"] .panel,
html[data-theme="light"] .card,
html[data-theme="light"] .memory-stat-card,
html[data-theme="light"] .memory-stat-panel,
html[data-theme="light"] .memory-timeline-panel,
html[data-theme="light"] .sorting-panel,
html[data-theme="light"] .live-insight-panel {
    background: #ffffff !important;
    color: #334155 !important;
    border-color: #e2e8f0 !important;
    box-shadow: 0 8px 24px rgba(15, 23, 42, .05) !important;
}
html[data-theme="light"] label,
html[data-theme="light"] p,
html[data-theme="light"] .field-label,
html[data-theme="light"] .field-value,
html[data-theme="light"] .sorting-description {
    color: #475569;
}
html[data-theme="light"] input,
html[data-theme="light"] select,
html[data-theme="light"] textarea {
    background: #ffffff !important;
    color: #172033 !important;
    border-color: #cbd5e1 !important;
}
html[data-theme="light"] a { color: #0f766e; }


/* =========================================
   PROOFPILOT CLEAN WHITE LIGHT MODE
   ========================================= */

html[data-theme="light"],
html[data-theme="light"] body {
    background: #ffffff !important;
    color: #171717 !important;
}

/* Main application surfaces */
html[data-theme="light"] main,
html[data-theme="light"] .main-content,
html[data-theme="light"] .container,
html[data-theme="light"] .content {
    background: #ffffff !important;
    color: #171717 !important;
}

/* Sidebar and navigation */
html[data-theme="light"] .sidebar {
    background: #ffffff !important;
    border-right-color: #e5e5e5 !important;
    box-shadow: none !important;
}

html[data-theme="light"] .sidebar a {
    color: #404040 !important;
}

html[data-theme="light"] .sidebar a:hover,
html[data-theme="light"] .sidebar a.active {
    background: #f5f5f5 !important;
    color: #171717 !important;
}

/* Headings */
html[data-theme="light"] h1,
html[data-theme="light"] h2,
html[data-theme="light"] h3,
html[data-theme="light"] h4,
html[data-theme="light"] h5,
html[data-theme="light"] h6,
html[data-theme="light"] strong {
    color: #171717 !important;
}

/* Normal text */
html[data-theme="light"] p,
html[data-theme="light"] li,
html[data-theme="light"] label,
html[data-theme="light"] .field-label,
html[data-theme="light"] .field-value,
html[data-theme="light"] .sorting-description {
    color: #444444 !important;
}

/* Cards, panels and content containers */
html[data-theme="light"] .card,
html[data-theme="light"] .panel,
html[data-theme="light"] .chart-card,
html[data-theme="light"] .settings-card,
html[data-theme="light"] .profile-container,
html[data-theme="light"] .memory-stat-card,
html[data-theme="light"] .memory-stat-panel,
html[data-theme="light"] .memory-timeline-panel,
html[data-theme="light"] .sorting-panel,
html[data-theme="light"] .live-insight-panel,
html[data-theme="light"] .decision-composer,
html[data-theme="light"] .score-summary {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04) !important;
}

/* Form controls */
html[data-theme="light"] input,
html[data-theme="light"] textarea,
html[data-theme="light"] select {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #d4d4d4 !important;
}

html[data-theme="light"] input::placeholder,
html[data-theme="light"] textarea::placeholder {
    color: #888888 !important;
}

/* Small controls */
html[data-theme="light"] .theme-toggle,
html[data-theme="light"] .sidebar-toggle,
html[data-theme="light"] .composer-icon-button,
html[data-theme="light"] .composer-preview {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
}

/* Analysis and code surfaces */
html[data-theme="light"] .analysis,
html[data-theme="light"] .analysis p,
html[data-theme="light"] .analysis li {
    color: #333333 !important;
}

html[data-theme="light"] .analysis code,
html[data-theme="light"] .analysis blockquote {
    background: #f5f5f5 !important;
    color: #222222 !important;
}

/* Mobile dashboard */
html[data-theme="light"] .dashboard-mobile-header {
    background: #ffffff !important;
    border-bottom-color: #e5e5e5 !important;
}

html[data-theme="light"] .dashboard-mobile-avatar-initial {
    background: #f5f5f5 !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
}


/* PROOFPILOT â€” DECISION HISTORY PAGE POLISH */
.container {
    max-width: 980px;
    margin: 0 auto;
    padding: 18px 12px 48px;
}
.container > h1 {
    font-size: clamp(28px, 4vw, 38px);
    line-height: 1.15;
    letter-spacing: -1.2px;
    font-weight: 800;
    margin: 18px 0 10px;
    color: #f1f5f9;
}
.container > p {
    color: #9aafc4;
    font-size: 15px;
    line-height: 1.7;
}
.panel {
    background: linear-gradient(145deg, #14263a, #102033) !important;
    border: 1px solid rgba(76, 205, 210, .17) !important;
    border-radius: 20px !important;
    padding: clamp(20px, 4vw, 34px) !important;
    margin: 26px 0 !important;
    box-shadow: 0 18px 45px rgba(0, 0, 0, .20) !important;
}
.panel h2 {
    color: #e6f5fa !important;
    font-size: 21px;
    font-weight: 750;
    letter-spacing: -.4px;
    margin: 0 0 18px;
}
.panel label {
    display: block;
    color: #b8ccdc;
    font-size: 13px;
    font-weight: 700;
    margin: 18px 0 9px;
}
.panel select {
    width: 100%;
    min-height: 52px;
    padding: 13px 15px;
    border: 1px solid #344d63;
    border-radius: 12px;
    background: #0c1b2c;
    color: #e6f4fa;
    font-size: 15px;
    outline: none;
    transition: border-color .2s, box-shadow .2s;
}
.panel select:focus {
    border-color: #22d3ee;
    box-shadow: 0 0 0 3px rgba(34, 211, 238, .13);
}
.panel button {
    min-height: 49px;
    border: 1px solid rgba(103, 232, 249, .35);
    border-radius: 12px;
    background: linear-gradient(135deg, #0891b2, #0d9488);
    color: #fff;
    font-size: 14px;
    font-weight: 750;
    letter-spacing: .1px;
    box-shadow: 0 8px 22px rgba(8, 145, 178, .18);
    transition: transform .18s, filter .18s, box-shadow .18s;
}
.panel button:hover {
    transform: translateY(-2px);
    filter: brightness(1.1);
    box-shadow: 0 12px 26px rgba(8, 145, 178, .25);
}
.comparison {
    background: #0b1929 !important;
    border: 1px solid #29445a !important;
    border-radius: 15px !important;
    padding: clamp(18px, 3vw, 28px) !important;
    color: #c7d8e6 !important;
    line-height: 1.8 !important;
    font-size: 15px !important;
}
.comparison h2,
.comparison h3,
.comparison h4 {
    color: #67e8f9 !important;
    margin-top: 22px;
    letter-spacing: -.3px;
}
.comparison p { color: #c7d8e6; }
.comparison li { margin: 8px 0; }
.comparison blockquote {
    background: rgba(20, 184, 166, .08) !important;
    border-left: 3px solid #2dd4bf !important;
    border-radius: 0 10px 10px 0;
    padding: 13px 17px;
}
.error {
    border-radius: 12px;
    padding: 15px 18px;
}
.container > p a {
    color: #67e8f9;
    font-weight: 650;
}
html[data-theme="light"] .container > h1,
html[data-theme="light"] .panel h2 {
    color: #172033 !important;
}
html[data-theme="light"] .container > p,
html[data-theme="light"] .panel label {
    color: #526477 !important;
}
html[data-theme="light"] .panel {
    background: linear-gradient(145deg, #ffffff, #f5f9fc) !important;
    border-color: #dce7ef !important;
    box-shadow: 0 12px 32px rgba(15, 23, 42, .07) !important;
}
html[data-theme="light"] .panel select {
    background: #fff !important;
    color: #172033 !important;
    border-color: #cbd8e3 !important;
}
html[data-theme="light"] .comparison {
    background: #f7fafc !important;
    color: #334155 !important;
    border-color: #dce7ef !important;
}
html[data-theme="light"] .comparison p,
html[data-theme="light"] .comparison li {
    color: #334155 !important;
}
html[data-theme="light"] .comparison h2,
html[data-theme="light"] .comparison h3,
html[data-theme="light"] .comparison h4 {
    color: #0f766e !important;
}
@media (max-width: 760px) {
    .container {
        padding: 12px 2px 32px;
    }
    .container > h1 {
        font-size: 27px;
        letter-spacing: -.7px;
    }
    .panel {
        margin: 18px 0 !important;
        border-radius: 16px !important;
    }
    .comparison {
        overflow-wrap: anywhere;
    }
}
@media (prefers-reduced-motion: reduce) {
    .panel button,
    .panel select {
        transition: none;
    }
}</style>
        </head>
        <body>
<button class="sidebar-toggle" id="sidebarToggle" type="button" aria-label="Open navigation">&#9776;</button>
<div class="sidebar-backdrop" id="sidebarBackdrop"></div>
<nav class="sidebar" id="proofpilotSidebar" aria-label="Main navigation">
<div class="sidebar-brand">ProofPilot <span>AI</span></div>
<button class="theme-toggle" type="button" data-theme-toggle aria-label="Switch to light mode">
<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42"/></svg>
<span data-theme-label>Switch to light mode</span></button>
<div class="sidebar-label">Workspace</div>
<a href="/overview" class="{{ 'active' if request.path == '/overview' else '' }}"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12 12 4l9 8"/><path d="M5.5 10.5V20h13v-9.5"/><path d="M9 20v-6h6v6"/></svg></span><span>Overview</span></a>
<a href="/dashboard"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="5" rx="2"/><rect x="13" y="10" width="8" height="11" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/></svg></span><span>Dashboard</span></a>
<a href="/app"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 3.5h7l5 5V20a1.5 1.5 0 0 1-1.5 1.5h-10A1.5 1.5 0 0 1 6 20V5a1.5 1.5 0 0 1 1-1.5Z"/><path d="M14 3.5V9h5M12 12v6m-3-3h6"/></svg></span><span>New Decision</span></a>
<a href="/compare" class="active" aria-current="page"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 11a8.5 8.5 0 1 1 2.2 6.2"/><path d="M3 4.5v6h6"/><path d="M12 7v5l3.5 2"/></svg></span><span>Decision History</span></a>
<a href="/memory"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="5" r="2.2"/><circle cx="5" cy="18" r="2.2"/><circle cx="19" cy="18" r="2.2"/><circle cx="12" cy="13" r="2.2"/><path d="M12 7.2v3.6M10.2 14.3l-3.4 2.4m7-2.4 3.4 2.4"/></svg></span><span>AI Decision Memory</span></a>
<a href="/insights"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 20.5h18"/><rect x="5" y="11" width="3.5" height="7" rx="1"/><rect x="10.3" y="6.5" width="3.5" height="11.5" rx="1"/><rect x="15.6" y="3" width="3.5" height="15" rx="1"/></svg></span><span>Insights</span></a>
<div class="sidebar-label">Account</div>
<a href="/profile"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="8" r="3.5"/><path d="M4.5 20a7.5 7.5 0 0 1 15 0"/></svg></span><span>Profile</span></a>
<a href="/settings"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 8.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7Z"/><path d="m19.2 13.7 1.1.9-1.5 2.6-1.4-.5a7.8 7.8 0 0 1-1.8 1l-.3 1.5h-3l-.3-1.5a7.8 7.8 0 0 1-1.8-1l-1.4.5-1.5-2.6 1.1-.9a7.5 7.5 0 0 1 0-2l-1.1-.9 1.5-2.6 1.4.5a7.8 7.8 0 0 1 1.8-1l.3-1.5h3l.3 1.5a7.8 7.8 0 0 1 1.8 1l1.4-.5 1.5 2.6-1.1.9a7.5 7.5 0 0 1 0 2Z"/></svg></span><span>Settings</span></a>
<a href="/logout"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 17l5-5-5-5M15 12H3"/><path d="M12 3h6a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-6"/></svg></span><span>Logout</span></a>
</nav>


<div class="pp-brand">
    <div class="pp-brand-mark">PP</div>
    <p class="pp-brand-name">ProofPilot <span>AI</span></p>
    <div class="pp-brand-tagline">Make Better Decisions. Build Better Outcomes.</div>
</div>

            <div class="container">
                <h1>ProofPilot Decision Comparison</h1>
                <p>Compare two previously saved decisions using AI.</p>

                <div class="panel">
                    <form method="POST">
                        <label>First Decision</label>
                        <select name="first_id" required>
                            <option value="">Select first decision</option>
                            {% for item in history %}
                                <option value="{{ item[0] }}">{{ item[1] }}</option>
                            {% endfor %}
                        </select>

                        <label>Second Decision</label>
                        <select name="second_id" required>
                            <option value="">Select second decision</option>
                            {% for item in history %}
                                <option value="{{ item[0] }}">{{ item[1] }}</option>
                            {% endfor %}
                        </select>

                        <button type="submit">Compare Decisions</button>
                    </form>
                </div>

                {% if error %}
                    <p class="error">{{ error }}</p>
                {% endif %}

                {% if comparison %}
                    <div class="panel">
                        <h2>AI Comparison Report</h2>
                        <div class="comparison">{{ format_ai_report(comparison) }}</div>
                        <button type="button" onclick="window.print()">Download Comparison as PDF</button>
                    </div>
                {% endif %}

                <p><a href="/app">Return to ProofPilot Dashboard</a></p>
            </div>

<script>
(function () {
    const sidebar = document.getElementById('proofpilotSidebar');
    const toggle = document.getElementById('sidebarToggle');
    const backdrop = document.getElementById('sidebarBackdrop');
    const themeButtons = document.querySelectorAll('[data-theme-toggle]');

    function applyTheme(theme) {
        if (theme !== 'dark' && theme !== 'light' && theme !== 'purple') theme = 'dark';
        document.documentElement.dataset.theme = theme;
        try { localStorage.setItem('proofpilot-theme', theme); } catch (e) {}
        themeButtons.forEach(function (button) {
            const label = theme === 'dark' ? 'Switch to light mode' : theme === 'light' ? 'Switch to purple mode' : 'Switch to dark mode';
            const text = button.querySelector('[data-theme-label]');
            if (text) text.textContent = label;
            button.setAttribute('aria-label', label);
        });
    }

    let savedTheme = 'dark';
    try { savedTheme = localStorage.getItem('proofpilot-theme') || 'dark'; } catch (e) {}
    applyTheme(savedTheme);

    themeButtons.forEach(function (button) {
        button.addEventListener('click', function () {
            applyTheme(({dark:'light',light:'purple',purple:'dark'})[document.documentElement.dataset.theme || 'dark']);
        });
    });

    function closeMenu() {
        if (sidebar) sidebar.classList.remove('open');
        if (backdrop) backdrop.classList.remove('open');
    }

    if (toggle && sidebar && backdrop) {
        toggle.addEventListener('click', function () {
            sidebar.classList.toggle('open');
            backdrop.classList.toggle('open');
        });
        backdrop.addEventListener('click', closeMenu);
        sidebar.querySelectorAll('a').forEach(function (link) {
            link.addEventListener('click', closeMenu);
        });
    }
})();
</script>

<script src="{{ url_for('static', filename='proofpilot-sidebar.js') }}"></script></body>
        </html>
    """, history=history, comparison=comparison, error=error)



@app.route("/dashboard")
@login_required
def dashboard():
    import re

    with sqlite3.connect(DATABASE) as conn:
        decisions = conn.execute(
            "SELECT id, decision, analysis, created_at FROM decision_history WHERE user_id = ? ORDER BY id",
            (session["user_id"],)
        ).fetchall()

        pending_tasks = conn.execute(
            "SELECT COUNT(*) FROM followup_tasks t JOIN decision_history d ON t.decision_id = d.id WHERE d.user_id = ? AND t.status = 'Pending'",
            (session["user_id"],)
        ).fetchone()[0]

        completed_tasks = conn.execute(
            "SELECT COUNT(*) FROM followup_tasks t JOIN decision_history d ON t.decision_id = d.id WHERE d.user_id = ? AND t.status = 'Completed'",
            (session["user_id"],)
        ).fetchone()[0]

    scores = []
    score_chart_data = []
    trend_scores = {}
    high_risk = 0
    risk_counts = {"Low": 0, "Medium": 0, "High": 0}

    for row in decisions:
        analysis = row[2]

        score_match = re.search(
            r"(?:DECISION QUALITY SCORE|Score):\s*(\d{1,3})\s*/\s*100",
            analysis,
            re.IGNORECASE
        )

        risk_match = re.search(
            r"RISK LEVEL:\s*(Low|Medium|High)",
            analysis,
            re.IGNORECASE
        )

        if score_match:
            score = int(score_match.group(1))
            if 0 <= score <= 100:
                scores.append(score)
                score_chart_data.append((row[1], score))
                decision_date = row[3][:10]
                trend_scores.setdefault(decision_date, []).append(score)

        if risk_match:
            risk = risk_match.group(1).capitalize()
            risk_counts[risk] += 1

            if risk == "High":
                high_risk += 1

    trend_chart_data = [
        (date, round(sum(day_scores) / len(day_scores), 1))
        for date, day_scores in sorted(trend_scores.items())
    ]

    average_score = round(sum(scores) / len(scores), 1) if scores else 0

    total_tasks = pending_tasks + completed_tasks

    completion_rate = (
        round((completed_tasks / total_tasks) * 100, 1)
        if total_tasks else 0
    )

    return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>ProofPilot AI Dashboard</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='proofpilot-theme.css') }}">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
* { box-sizing: border-box; }

body {
    margin: 0;
    padding: 35px;
    min-height: 100vh;
    background: #0b1220;
    color: #f1f5f9;
    font-family: Arial, sans-serif;
}


.brand {
    text-align: center;
    margin-bottom: 28px;
}
.brand-mark {
    width: 54px;
    height: 54px;
    margin: 0 auto 10px;
    border: 2px solid #2dd4bf;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #2dd4bf;
    font-size: 21px;
    font-weight: 800;
    box-shadow: 0 0 18px rgba(45,212,191,.22);
    animation: brandPulse 3s ease-in-out infinite;
}
.brand-name {
    margin: 0;
    color: #f1f5f9;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: .3px;
}
.brand-name span { color: #2dd4bf; }
.brand-tagline {
    margin-top: 6px;
    color: #94a3b8;
    font-size: 12px;
    letter-spacing: .5px;
}
@keyframes brandPulse {
    0%, 100% { box-shadow: 0 0 12px rgba(45,212,191,.16); }
    50% { box-shadow: 0 0 24px rgba(45,212,191,.38); }
}
@media (prefers-reduced-motion: reduce) {
    .brand-mark { animation: none; }
}

.container {
    max-width: 1250px;
    margin: auto;
}

h1 {
    color: #f1f5f9;
    text-align: left;
    font-size: 32px;
    letter-spacing: -.8px;
    margin-bottom: 8px;
}

.container > p {
    color: #94a3b8;
    text-align: left !important;
    margin-bottom: 32px;
    line-height: 1.7;
}

.grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 18px;
    margin-top: 25px;
}

.card {
    background: linear-gradient(145deg, #172b38, #142235);
    border: 1px solid #294052;
    border-radius: 16px;
    padding: 24px;
    text-align: left;
    min-height: 140px;
    box-shadow: 0 10px 28px rgba(0,0,0,.2);
    transition: transform .2s, border-color .2s;
}

.card:hover {
    transform: translateY(-4px);
    border-color: #2dd4bf;
}

.card h2 {
    color: #a8bacb;
    font-size: 13px;
    margin: 0 0 17px;
}

.number {
    color: #f1f5f9;
    font-size: 35px;
    font-weight: 800;
    margin: 0;
}

.card:nth-child(2) .number { color: #2dd4bf; }
.card:nth-child(3) .number { color: #f87171; }
.card:nth-child(4) .number { color: #e5b76a; }
.card:nth-child(5) .number { color: #4ade80; }
.card:nth-child(6) .number { color: #99f6e4; }

.container > h2 {
    color: #f1f5f9 !important;
    font-size: 22px;
    margin-top: 42px !important;
    margin-bottom: 18px;
}

.analytics-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
    gap: 20px;
    margin-top: 20px;
}

.chart-card {
    background: #142235;
    border: 1px solid #294052;
    padding: 26px;
    border-radius: 16px;
    overflow: hidden;
    min-width: 0;
    box-shadow: 0 10px 28px rgba(0,0,0,.16);
}

.chart-card h2 {
    color: #e2e8f0;
    font-size: 16px;
    margin: 0 0 25px;
}

.bar-row { margin: 22px 0; }

.bar-label {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 9px;
    font-size: 13px;
    color: #cbd5e1;
}

.bar-label strong { color: #f1f5f9; }

.bar-track {
    background: #263b4b;
    height: 10px;
    border-radius: 10px;
    overflow: hidden;
}

.bar-fill {
    height: 100%;
    border-radius: 10px;
    background: #2dd4bf;
}

.quality-fill {
    background: linear-gradient(90deg, #0f9f91, #5eead4);
}

.risk-low { background: #22c55e; }
.risk-medium { background: #e5b76a; }
.risk-high { background: #ef4444; }
.completed-fill { background: #2dd4bf; }
.pending-fill { background: #e5b76a; }

.back {
    text-align: center;
    margin-top: 40px;
    padding: 22px;
    border-top: 1px solid #294052;
}

a {
    color: #2dd4bf;
    text-decoration: none;
}

a:hover {
    color: #99f6e4;
}

@media (max-width: 650px) {
    body { padding: 22px 14px; }
    h1 { font-size: 26px; }

    .grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 12px;
    }

    .card {
        padding: 14px;
        min-height: 120px;
    }

    .card h2 { font-size: 14px; }
    .number { font-size: 30px; }
    .analytics-grid { grid-template-columns: 1fr; }
    .chart-card { padding: 19px; }
}

@media print {
    body { background: white; color: black; }

    .card, .chart-card {
        background: white;
        color: black;
        border: 1px solid #ddd;
        box-shadow: none;
    }

    h1, .container > h2, .card h2,
    .chart-card h2, .number, .bar-label,
    .bar-label strong {
        color: black !important;
    }
}

@media (max-width: 420px) {
    .grid {
        grid-template-columns: 1fr;
    }

    .card {
        min-height: auto;
        padding: 16px;
    }

    .number {
        font-size: 32px;
    }

    .chart-card {
        padding: 16px;
    }

    .back {
        margin-top: 28px;
        padding: 18px 8px;
    }
}

/* ProofPilot left navigation */
body { padding-left: 285px; }
.sidebar {
    position: fixed; top: 0; left: 0; bottom: 0; width: 260px;
    padding: 28px 18px; background: #101c2d;
    border-right: 1px solid #26394d; z-index: 1000;
    overflow-y: auto;
}
.sidebar-brand { color: #f1f5f9; font-size: 22px; font-weight: 800; margin: 0 0 32px 8px; }
.sidebar-brand span { color: #2dd4bf; }

.theme-toggle {
    display: flex;
    align-items: center;
    gap: 11px;
    width: 100%;
    margin: -18px 0 24px;
    padding: 11px 13px;
    border: 1px solid #30445a;
    border-radius: 11px;
    background: #17283b;
    color: #cbd5e1;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: background .2s, border-color .2s;
}
.theme-toggle:hover {
    background: rgba(45,212,191,.12);
    border-color: #2dd4bf;
}
.theme-toggle svg {
    width: 19px;
    height: 19px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.8;
    stroke-linecap: round;
    stroke-linejoin: round;
}

.sidebar-label { color: #718096; font-size: 11px; font-weight: 700; letter-spacing: 1.2px; margin: 24px 8px 10px; text-transform: uppercase; }
.sidebar a { display: block; color: #cbd5e1; text-decoration: none; padding: 11px 12px; margin: 4px 0; border-radius: 9px; font-size: 14px; }
.sidebar a:hover, .sidebar a.active { background: rgba(45,212,191,.13); color: #2dd4bf; }
.container { margin-left: 0; max-width: 1250px; }
.sidebar-toggle {
    display: none; position: fixed; top: 14px; left: 14px; z-index: 1100;
    padding: 10px 14px; border: 1px solid #385266; border-radius: 9px;
    background: #101c2d; color: #2dd4bf; font-size: 20px; cursor: pointer;
}
.sidebar-backdrop { display: none; }
.dashboard-mobile-header { display: none; }

@media (max-width: 760px) {
    body {
        padding: 76px 14px 20px !important;
        overflow-x: hidden;
    }
    .dashboard-mobile-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        height: 64px;
        padding: 0 14px;
        background: #0b1220;
        border-bottom: 1px solid #26394d;
        z-index: 1300;
    }
    .sidebar-toggle {
        position: static;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 44px;
        height: 44px;
        padding: 0;
        border: 1px solid #385266;
        border-radius: 9px;
        background: #101c2d;
        color: #2dd4bf;
        font-size: 25px;
        line-height: 1;
        cursor: pointer;
    }
    .dashboard-mobile-profile {
        display: flex;
        align-items: center;
        gap: 9px;
        min-width: 0;
        margin-left: auto;
    }
    .dashboard-mobile-avatar {
        display: block;
        width: 36px;
        height: 36px;
        flex: 0 0 36px;
        border-radius: 50%;
        object-fit: cover;
        border: 1px solid #385266;
    }
    .dashboard-mobile-avatar-initial {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        background: #17283b;
        color: #2dd4bf;
        font-weight: 700;
    }
    .dashboard-mobile-profile-name {
        max-width: 150px;
        overflow: hidden;
        color: #f1f5f9;
        font-size: 14px;
        font-weight: 600;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .sidebar {
        position: fixed;
        top: 0;
        left: 0;
        bottom: 0;
        width: 260px;
        max-width: 85vw;
        z-index: 1200;
        transform: translateX(-110%);
        visibility: hidden;
        transition: transform .25s ease, visibility .25s ease;
        pointer-events: none;
    }
    .sidebar.open {
        transform: translateX(0);
        visibility: visible;
        pointer-events: auto;
    }
    .sidebar-backdrop.open {
        display: block;
        position: fixed;
        inset: 0;
        z-index: 1100;
        background: rgba(0,0,0,.55);
    }
    .container {
        width: 100%;
        margin: 0 auto;
        max-width: 100%;
    }
}


.sidebar a { display:flex; align-items:center; gap:12px; }
.nav-badge {
    width:32px; height:32px; flex:0 0 32px;
    display:inline-flex; align-items:center; justify-content:center;
    border:1px solid #34485d; border-radius:9px;
    background:#17263a; color:#9fb0c3;
    font-size:10px; font-weight:800; letter-spacing:.4px;
}
.sidebar a:hover .nav-badge,
.sidebar a.active .nav-badge {
    background:rgba(45,212,191,.16);
    border-color:#2dd4bf; color:#2dd4bf;
}


.nav-badge svg {
    width: 18px;
    height: 18px;
    display: block;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.7;
    stroke-linecap: round;
    stroke-linejoin: round;
}


.sidebar a.sidebar-section-link {
    display: block;
    margin: 24px 8px 10px;
    padding: 0;
    color: #718096;
    background: transparent;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.2px;
    text-transform: uppercase;
}
.sidebar a.sidebar-section-link:hover {
    color: #2dd4bf;
    background: transparent;
}


/* ProofPilot dashboard light theme */
html[data-theme="light"] body {
    background: #f4f7fb !important;
    color: #172033 !important;
}

html[data-theme="light"] .sidebar {
    background: #ffffff !important;
    border-right-color: #e2e8f0 !important;
    box-shadow: 4px 0 22px rgba(15, 23, 42, .05);
}

html[data-theme="light"] .sidebar-brand,
html[data-theme="light"] h1,
html[data-theme="light"] .container > h2 {
    color: #172033 !important;
}

html[data-theme="light"] .sidebar a {
    color: #475569 !important;
}

html[data-theme="light"] .sidebar a:hover,
html[data-theme="light"] .sidebar a.active {
    color: #0f766e !important;
    background: #e6f7f4 !important;
}

html[data-theme="light"] .theme-toggle {
    background: #f1f5f9 !important;
    color: #334155 !important;
    border-color: #dbe3ec !important;
}

html[data-theme="light"] .container > p,
html[data-theme="light"] .card h2,
html[data-theme="light"] .bar-label {
    color: #64748b !important;
}

html[data-theme="light"] .card,
html[data-theme="light"] .chart-card {
    background: #ffffff !important;
    color: #172033 !important;
    border-color: #e2e8f0 !important;
    box-shadow: 0 8px 24px rgba(15, 23, 42, .06) !important;
}

html[data-theme="light"] .number,
html[data-theme="light"] .bar-label strong,
html[data-theme="light"] .chart-card h2 {
    color: #172033 !important;
}

html[data-theme="light"] .bar-track {
    background: #e2e8f0 !important;
}


/* =========================================
   PROOFPILOT CLEAN WHITE LIGHT MODE
   ========================================= */

html[data-theme="light"],
html[data-theme="light"] body {
    background: #ffffff !important;
    color: #171717 !important;
}

/* Main application surfaces */
html[data-theme="light"] main,
html[data-theme="light"] .main-content,
html[data-theme="light"] .container,
html[data-theme="light"] .content {
    background: #ffffff !important;
    color: #171717 !important;
}

/* Sidebar and navigation */
html[data-theme="light"] .sidebar {
    background: #ffffff !important;
    border-right-color: #e5e5e5 !important;
    box-shadow: none !important;
}

html[data-theme="light"] .sidebar a {
    color: #404040 !important;
}

html[data-theme="light"] .sidebar a:hover,
html[data-theme="light"] .sidebar a.active {
    background: #f5f5f5 !important;
    color: #171717 !important;
}

/* Headings */
html[data-theme="light"] h1,
html[data-theme="light"] h2,
html[data-theme="light"] h3,
html[data-theme="light"] h4,
html[data-theme="light"] h5,
html[data-theme="light"] h6,
html[data-theme="light"] strong {
    color: #171717 !important;
}

/* Normal text */
html[data-theme="light"] p,
html[data-theme="light"] li,
html[data-theme="light"] label,
html[data-theme="light"] .field-label,
html[data-theme="light"] .field-value,
html[data-theme="light"] .sorting-description {
    color: #444444 !important;
}

/* Cards, panels and content containers */
html[data-theme="light"] .card,
html[data-theme="light"] .panel,
html[data-theme="light"] .chart-card,
html[data-theme="light"] .settings-card,
html[data-theme="light"] .profile-container,
html[data-theme="light"] .memory-stat-card,
html[data-theme="light"] .memory-stat-panel,
html[data-theme="light"] .memory-timeline-panel,
html[data-theme="light"] .sorting-panel,
html[data-theme="light"] .live-insight-panel,
html[data-theme="light"] .decision-composer,
html[data-theme="light"] .score-summary {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04) !important;
}

/* Form controls */
html[data-theme="light"] input,
html[data-theme="light"] textarea,
html[data-theme="light"] select {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #d4d4d4 !important;
}

html[data-theme="light"] input::placeholder,
html[data-theme="light"] textarea::placeholder {
    color: #888888 !important;
}

/* Small controls */
html[data-theme="light"] .theme-toggle,
html[data-theme="light"] .sidebar-toggle,
html[data-theme="light"] .composer-icon-button,
html[data-theme="light"] .composer-preview {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
}

/* Analysis and code surfaces */
html[data-theme="light"] .analysis,
html[data-theme="light"] .analysis p,
html[data-theme="light"] .analysis li {
    color: #333333 !important;
}

html[data-theme="light"] .analysis code,
html[data-theme="light"] .analysis blockquote {
    background: #f5f5f5 !important;
    color: #222222 !important;
}

/* Mobile dashboard */
html[data-theme="light"] .dashboard-mobile-header {
    background: #ffffff !important;
    border-bottom-color: #e5e5e5 !important;
}

html[data-theme="light"] .dashboard-mobile-avatar-initial {
    background: #f5f5f5 !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
}


/* PROOFPILOT DASHBOARD ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â MODERN VISUAL REDESIGN */
.container {
    max-width: 1320px;
    padding-top: 28px;
}
.container > p:first-child {
    color: #91a9bb !important;
    font-size: 14px;
    margin: 0 0 30px !important;
    padding: 18px 22px;
    background: linear-gradient(110deg, rgba(22, 65, 82, .62), rgba(13, 35, 51, .25));
    border: 1px solid rgba(75, 205, 220, .17);
    border-radius: 15px;
}
.container > p:first-child::before {
    content: "Your decision command center";
    display: block;
    color: #e8f7fc;
    font-size: clamp(23px, 3vw, 30px);
    font-weight: 750;
    letter-spacing: -.8px;
    margin-bottom: 7px;
}
.container > .grid {
    gap: 18px;
    margin-top: 24px;
}
.container > .grid .card {
    position: relative;
    min-height: 154px;
    padding: 23px;
    overflow: hidden;
    background: linear-gradient(145deg, #142d3c 0%, #102333 58%, #10202f 100%);
    border: 1px solid rgba(104, 173, 195, .19);
    border-radius: 19px;
    box-shadow: 0 12px 30px rgba(0, 0, 0, .17);
    transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease;
}
.container > .grid .card::after {
    content: "";
    position: absolute;
    width: 105px;
    height: 105px;
    right: -42px;
    top: -43px;
    border-radius: 50%;
    background: rgba(48, 211, 220, .07);
    pointer-events: none;
}
.container > .grid .card:hover {
    transform: translateY(-4px);
    border-color: rgba(64, 220, 230, .55);
    box-shadow: 0 16px 34px rgba(0, 0, 0, .25), 0 0 20px rgba(35, 190, 205, .07);
}
.container > .grid .card h2 {
    color: #9bb4c5;
    font-size: 12px;
    font-weight: 650;
    letter-spacing: .55px;
    text-transform: uppercase;
    line-height: 1.5;
    margin-bottom: 20px;
}
.container > .grid .card .number {
    color: #f0fbff;
    font-size: clamp(29px, 3vw, 37px);
    font-weight: 780;
    letter-spacing: -1.3px;
    font-variant-numeric: tabular-nums;
}
.container > .grid .card:nth-child(2) .number,
.container > .grid .card:nth-child(6) .number {
    color: #52e1e8;
}
.container > .grid .card:nth-child(3) .number {
    color: #ff858b;
}
.container > .grid .card:nth-child(4) .number {
    color: #f4c779;
}
.container > .grid .card:nth-child(5) .number {
    color: #6de0b0;
}
.container > h2 {
    color: #e9f7fc !important;
    font-size: 20px !important;
    font-weight: 720;
    letter-spacing: -.35px;
    margin-top: 42px !important;
    margin-bottom: 18px;
}
.container > .analytics-grid {
    gap: 18px;
    margin-top: 18px;
}
.container > .analytics-grid .chart-card {
    padding: 25px;
    background: linear-gradient(145deg, #122a39, #101f30);
    border: 1px solid rgba(104, 173, 195, .18);
    border-radius: 19px;
    box-shadow: 0 12px 30px rgba(0, 0, 0, .15);
}
.container > .analytics-grid .chart-card h2 {
    color: #e5f5fa;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: -.15px;
    margin-bottom: 25px;
}
.container > .analytics-grid .bar-row {
    margin: 23px 0;
}
.container > .analytics-grid .bar-label {
    color: #a9bfcd;
    font-size: 12px;
}
.container > .analytics-grid .bar-label strong {
    color: #e7f8fc;
    font-variant-numeric: tabular-nums;
}
.container > .analytics-grid .bar-track {
    height: 9px;
    background: #263d4d;
    border-radius: 20px;
}
.container > .analytics-grid .bar-fill {
    border-radius: 20px;
    box-shadow: 0 0 12px rgba(63, 218, 220, .17);
}
.container > .analytics-grid .quality-fill {
    background: linear-gradient(90deg, #159b9e, #53e2e5);
}
.container > .analytics-grid .completed-fill {
    background: linear-gradient(90deg, #159b78, #5ce0ad);
}
.container > .analytics-grid .pending-fill {
    background: linear-gradient(90deg, #b47b35, #f4c779);
}
.container > .back {
    border-top-color: rgba(104, 173, 195, .17);
}
.container > .back a {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 11px 18px;
    border: 1px solid rgba(68, 213, 225, .28);
    border-radius: 12px;
    background: rgba(32, 157, 171, .1);
    color: #69e2e9;
    font-size: 13px;
    font-weight: 650;
    transition: background .2s ease, border-color .2s ease;
}
.container > .back a:hover {
    background: rgba(32, 157, 171, .19);
    border-color: rgba(68, 213, 225, .6);
}
html[data-theme="light"] .container > p:first-child {
    color: #526b7c !important;
    background: linear-gradient(110deg, #edfaff, #f5fbff);
    border-color: #d5eaf0;
}
html[data-theme="light"] .container > p:first-child::before {
    color: #17384b;
}
html[data-theme="light"] .container > .grid .card,
html[data-theme="light"] .container > .analytics-grid .chart-card {
    background: linear-gradient(145deg, #ffffff, #f4f9fc);
    border-color: #dce8ef;
    box-shadow: 0 8px 22px rgba(31, 69, 90, .07);
}
html[data-theme="light"] .container > .grid .card h2,
html[data-theme="light"] .container > .analytics-grid .bar-label {
    color: #60798a;
}
html[data-theme="light"] .container > .grid .card .number,
html[data-theme="light"] .container > .analytics-grid .bar-label strong,
html[data-theme="light"] .container > .analytics-grid .chart-card h2 {
    color: #17384b;
}
html[data-theme="light"] .container > .analytics-grid .bar-track {
    background: #e3edf2;
}
@media (max-width: 760px) {
    .container {
        padding-top: 10px;
    }
    .container > p:first-child {
        padding: 16px;
        margin-bottom: 22px !important;
    }
    .container > .grid .card {
        min-height: 132px;
        padding: 17px;
        border-radius: 15px;
    }
    .container > .analytics-grid .chart-card {
        padding: 19px;
        border-radius: 15px;
    }
}
@media (prefers-reduced-motion: reduce) {
    .container > .grid .card,
    .container > .back a {
        transition: none;
    }
}</style>
        </head>
        <body>

        <header class="dashboard-mobile-header">
            <button type="button" class="sidebar-toggle" id="sidebarToggle"
                    aria-label="Open navigation" aria-controls="proofpilotSidebar"
                    aria-expanded="false">&#9776;</button>
            <div class="dashboard-mobile-profile">
                {% if session.get("profile_photo") and profile_photo_exists(session.get("profile_photo"), session.get("user_id")) %}
                    <img src="{{ url_for('profile_photo', filename=session['profile_photo']) }}"
                         alt="Profile photo" class="dashboard-mobile-avatar">
                {% else %}
                    <span class="dashboard-mobile-avatar" style="display:inline-flex;align-items:center;justify-content:center;background:{{ avatar_gradient(session.get('user_id')) }};border:1px solid rgba(255,255,255,.25);"><svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true"><circle cx="12" cy="8" r="4" fill="white"/><path d="M4 21c0-4.4 3.6-8 8-8s8 3.6 8 8" fill="white"/></svg></span>
                {% endif %}
            </div>
        </header>
        <div class="sidebar-backdrop" id="sidebarBackdrop"></div>
        <nav class="sidebar" id="proofpilotSidebar" aria-label="Main navigation">
            <div class="sidebar-brand">ProofPilot <span>AI</span></div>
            <button type="button" class="theme-toggle" data-theme-toggle aria-label="Switch to light mode">
                <svg class="theme-icon" viewBox="0 0 24 24" aria-hidden="true">
                    <circle cx="12" cy="12" r="4"/>
                    <path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42"/>
                </svg>
                <span>Light mode</span>
            </button>
            <a href="/dashboard" class="sidebar-label sidebar-section-link">Main</a>
<a href="/overview" class="{{ 'active' if request.path == '/overview' else '' }}"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12 12 4l9 8"/><path d="M5.5 10.5V20h13v-9.5"/><path d="M9 20v-6h6v6"/></svg></span><span>Overview</span></a>
            <a href="/dashboard" class="{{ 'active' if request.path == '/dashboard' else '' }}"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="5" rx="2"/><rect x="13" y="10" width="8" height="11" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/></svg></span> Dashboard</a>
            <a href="/app" class="{{ 'active' if request.path == '/app' else '' }}"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 3.5h7l5 5V20a1.5 1.5 0 0 1-1.5 1.5h-10A1.5 1.5 0 0 1 6 20V5a1.5 1.5 0 0 1 1-1.5Z"/><path d="M14 3.5V9h5M12 12v6m-3-3h6"/></svg></span> New Decision</a>
            <a href="/compare" class="{{ 'active' if request.path == '/compare' else '' }}"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 11a8.5 8.5 0 1 1 2.2 6.2"/><path d="M3 4.5v6h6"/><path d="M12 7v5l3.5 2"/></svg></span> Decision History</a>
            <a href="/memory" class="{{ 'active' if request.path == '/memory' else '' }}"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="5" r="2.2"/><circle cx="5" cy="18" r="2.2"/><circle cx="19" cy="18" r="2.2"/><circle cx="12" cy="13" r="2.2"/><path d="M12 7.2v3.6M10.2 14.3l-3.4 2.4m7-2.4 3.4 2.4"/></svg></span> AI Decision Memory</a>
            <a href="/insights" class="{{ 'active' if request.path == '/insights' else '' }}"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 20.5h18"/><rect x="5" y="11" width="3.5" height="7" rx="1"/><rect x="10.3" y="6.5" width="3.5" height="11.5" rx="1"/><rect x="15.6" y="3" width="3.5" height="15" rx="1"/></svg></span> Insights</a>
            <div class="sidebar-label">Account</div>
            <a href="/profile" class="{{ 'active' if request.path == '/profile' else '' }}"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="8" r="3.5"/><path d="M4.5 20a7.5 7.5 0 0 1 15 0"/></svg></span> Profile</a>
            <a href="/settings" class="{{ 'active' if request.path == '/settings' else '' }}"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 8.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7Z"/><path d="m19.2 13.7 1.1.9-1.5 2.6-1.4-.5a7.8 7.8 0 0 1-1.8 1l-.3 1.5h-3l-.3-1.5a7.8 7.8 0 0 1-1.8-1l-1.4.5-1.5-2.6 1.1-.9a7.5 7.5 0 0 1 0-2l-1.1-.9 1.5-2.6 1.4.5a7.8 7.8 0 0 1 1.8-1l.3-1.5h3l.3 1.5a7.8 7.8 0 0 1 1.8 1l1.4-.5 1.5 2.6-1.1.9a7.5 7.5 0 0 1 0 2Z"/></svg></span> Settings</a>
            <a href="/logout"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 17l5-5-5-5M15 12H3"/><path d="M12 3h6a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-6"/></svg></span> Log out</a>
        </nav>

            <div class="container">
                <p style="text-align:center;">
                    An overview of your decisions and follow-up progress.
                </p>

                <div class="grid">
                    <div class="card">
                        <h2>Total Decisions Analysed</h2>
                        <div class="number">{{ total_decisions }}</div>
                    </div>

                    <div class="card">
                        <h2>Average Quality Score</h2>
                        <div class="number">{{ average_score }}/100</div>
                    </div>

                    <div class="card">
                        <h2>High-Risk Decisions</h2>
                        <div class="number">{{ high_risk }}</div>
                    </div>

                    <div class="card">
                        <h2>Pending Tasks</h2>
                        <div class="number">{{ pending_tasks }}</div>
                    </div>

                    <div class="card">
                        <h2>Completed Tasks</h2>
                        <div class="number">{{ completed_tasks }}</div>
                    </div>

                    <div class="card">
                        <h2>Task Completion Rate</h2>
                        <div class="number">{{ completion_rate }}%</div>
                    </div>
                </div>

                <h2 style="margin-top:40px; color:#60a5fa;">Visual Analytics</h2>

                <div class="analytics-grid">
                    <div class="chart-card">
                        <h2>Decision Quality Scores</h2>
                        {% if score_chart_data %}
                            {% for item in score_chart_data %}
                                <div class="bar-row">
                                    <div class="bar-label">
                                        <span>{{ item[0] }}</span>
                                        <strong>{{ item[1] }}/100</strong>
                                    </div>
                                    <div class="bar-track">
                                        <div class="bar-fill quality-fill" style="width:{{ item[1] }}%;"></div>
                                    </div>
                                </div>
                            {% endfor %}
                        {% else %}
                            <p>No saved quality scores available yet.</p>
                        {% endif %}
                    </div>

                    <div class="chart-card">
                        <h2>Risk Distribution</h2>
                        {% for label in ["Low", "Medium", "High"] %}
                            <div class="bar-row">
                                <div class="bar-label">
                                    <span>{{ label }} Risk</span>
                                    <strong>{{ risk_counts[label] }}</strong>
                                </div>
                                <div class="bar-track">
                                    <div class="bar-fill risk-{{ label|lower }}" style="width:{{ (risk_counts[label] / total_decisions * 100) if total_decisions else 0 }}%;"></div>
                                </div>
                            </div>
                        {% endfor %}
                    </div>

                    <div class="chart-card">
                        <h2>Task Progress</h2>
                        <div class="bar-row">
                            <div class="bar-label">
                                <span>Completed</span>
                                <strong>{{ completed_tasks }}</strong>
                            </div>
                            <div class="bar-track">
                                <div class="bar-fill completed-fill" style="width:{{ completion_rate }}%;"></div>
                            </div>
                        </div>

                        <div class="bar-row">
                            <div class="bar-label">
                                <span>Pending</span>
                                <strong>{{ pending_tasks }}</strong>
                            </div>
                            <div class="bar-track">
                                <div class="bar-fill pending-fill" style="width:{{ 100 - completion_rate }}%;"></div>
                            </div>
                        </div>
                    </div>
                </div>

                <div class="analytics-grid">
                    <div class="chart-card">
                        <h2>Decision Quality Trend</h2>
                        {% if trend_chart_data %}
                            {% for item in trend_chart_data %}
                                <div class="bar-row">
                                    <div class="bar-label">
                                        <span>{{ item[0] }}</span>
                                        <strong>{{ item[1] }}/100</strong>
                                    </div>
                                    <div class="bar-track">
                                        <div class="bar-fill quality-fill" style="width:{{ item[1] }}%;"></div>
                                    </div>
                                </div>
                            {% endfor %}
                        {% else %}
                            <p>No decision trend data available yet.</p>
                        {% endif %}
                    </div>
                </div>

                <div class="back">
                    <a href="/app">Return to ProofPilot Dashboard</a>
                </div>
            </div>

        <script>
        (function () {
            const sidebar = document.getElementById('proofpilotSidebar');
            const toggle = document.getElementById('sidebarToggle');
            const backdrop = document.getElementById('sidebarBackdrop');

            const themeButtons = document.querySelectorAll('[data-theme-toggle]');

            function applyTheme(theme) {
        if (theme !== 'dark' && theme !== 'light' && theme !== 'purple') theme = 'dark';
                document.documentElement.dataset.theme = theme;
                localStorage.setItem('proofpilot-theme', theme);

                themeButtons.forEach(function (button) {
                    const label = button.querySelector('span');
                    const nextLabel = theme === 'dark' ? 'Light mode' : theme === 'light' ? 'Purple mode' : 'Dark mode';

                    if (label) {
                        label.textContent = nextLabel;
                    }

                    button.setAttribute(
                        'aria-label',
                        'Switch to ' + nextLabel.toLowerCase()
                    );
                });
            }

            const savedTheme = localStorage.getItem('proofpilot-theme') || 'dark';
            applyTheme(savedTheme);

            themeButtons.forEach(function (button) {
                button.addEventListener('click', function () {
                    const currentTheme = document.documentElement.dataset.theme || 'dark';
                    applyTheme(({dark:'light',light:'purple',purple:'dark'})[currentTheme]);
                });
            });

            function closeMenu() {
                sidebar.classList.remove('open');
                backdrop.classList.remove('open');
                toggle.setAttribute('aria-expanded', 'false');
            }
            toggle.addEventListener('click', function () {
                const opening = !sidebar.classList.contains('open');
                sidebar.classList.toggle('open', opening);
                backdrop.classList.toggle('open', opening);
                toggle.setAttribute('aria-expanded', String(opening));
            });
            backdrop.addEventListener('click', closeMenu);
        })();
        </script>

        <script src="{{ url_for('static', filename='proofpilot-sidebar.js') }}"></script></body>
        </html>
    """,
        total_decisions=len(decisions),
        average_score=average_score,
        high_risk=high_risk,
        pending_tasks=pending_tasks,
        completed_tasks=completed_tasks,
        completion_rate=completion_rate,
        score_chart_data=score_chart_data,
        risk_counts=risk_counts,
        trend_chart_data=trend_chart_data
    )



@app.route("/overview")
@login_required
def overview():
    import re

    user_id = session["user_id"]
    with sqlite3.connect(DATABASE) as conn:
        decisions = conn.execute(
            "SELECT id, decision, analysis, created_at FROM decision_history WHERE user_id = ? ORDER BY id",
            (user_id,)
        ).fetchall()

        pending_tasks = conn.execute(
            "SELECT COUNT(*) FROM followup_tasks t JOIN decision_history d ON t.decision_id = d.id WHERE d.user_id = ? AND t.status = 'Pending'",
            (user_id,)
        ).fetchone()[0]

        completed_tasks = conn.execute(
            "SELECT COUNT(*) FROM followup_tasks t JOIN decision_history d ON t.decision_id = d.id WHERE d.user_id = ? AND t.status = 'Completed'",
            (user_id,)
        ).fetchone()[0]

        recent_rows = conn.execute(
            "SELECT id, decision, analysis, created_at FROM decision_history WHERE user_id = ? ORDER BY id DESC LIMIT 6",
            (user_id,)
        ).fetchall()

    scores = []
    risk_counts = {"Low": 0, "Medium": 0, "High": 0}
    trend_scores = {}

    for row in decisions:
        analysis = row[2] or ""
        score_match = re.search(
            r"(?:DECISION QUALITY SCORE|Score):\s*(\d{1,3})\s*/\s*100",
            analysis, re.IGNORECASE
        )
        risk_match = re.search(
            r"RISK LEVEL:\s*(Low|Medium|High)",
            analysis, re.IGNORECASE
        )

        if score_match:
            score = int(score_match.group(1))
            if 0 <= score <= 100:
                scores.append(score)
                trend_scores.setdefault((row[3] or "")[:10], []).append(score)

        if risk_match:
            risk_counts[risk_match.group(1).capitalize()] += 1

    average_score = round(sum(scores) / len(scores), 1) if scores else 0
    total_decisions = len(decisions)
    total_tasks = pending_tasks + completed_tasks
    completion_rate = round(completed_tasks / total_tasks * 100, 1) if total_tasks else 0
    risk_total = sum(risk_counts.values())

    risk_percentages = {
        level: round(count / risk_total * 100, 1) if risk_total else 0
        for level, count in risk_counts.items()
    }

    trend_points = [
        {"date": date, "score": round(sum(day_scores) / len(day_scores), 1)}
        for date, day_scores in sorted(trend_scores.items())[-10:]
    ]

    recent_decisions = []
    for row in recent_rows:
        analysis = row[2] or ""
        score_match = re.search(
            r"(?:DECISION QUALITY SCORE|Score):\s*(\d{1,3})\s*/\s*100",
            analysis, re.IGNORECASE
        )
        risk_match = re.search(
            r"RISK LEVEL:\s*(Low|Medium|High)",
            analysis, re.IGNORECASE
        )
        recent_decisions.append({
            "id": row[0],
            "decision": row[1],
            "created_at": row[3],
            "score": int(score_match.group(1)) if score_match else None,
            "risk": risk_match.group(1).capitalize() if risk_match else None
        })

    insights = []
    if total_decisions:
        if average_score >= 80:
            insights.append({"icon": "?", "title": "Strong decision quality", "text": "Your average quality score is " + str(average_score) + "/100. Keep reviewing assumptions and outcomes to maintain this standard."})
        elif scores:
            insights.append({"icon": "?", "title": "Room to strengthen decisions", "text": "Your average quality score is " + str(average_score) + "/100. Review lower-scoring analyses to identify areas for improvement."})
        else:
            insights.append({"icon": "?", "title": "Build your score history", "text": "Your saved decisions do not yet contain a recognised quality score. New scored analyses will build your trend."})

        if risk_counts["High"]:
            insights.append({"icon": "!", "title": "Review high-risk decisions", "text": str(risk_counts["High"]) + " saved decision(s) are marked high risk. Revisit their reports and mitigation steps."})
        elif risk_total:
            insights.append({"icon": "?", "title": "No high-risk flags detected", "text": "None of the decisions with a detected risk level are currently marked high risk."})

        if total_tasks:
            insights.append({"icon": "?", "title": "Follow-through progress", "text": str(completed_tasks) + " of " + str(total_tasks) + " tracked tasks are complete (" + str(completion_rate) + "%)."})
        else:
            insights.append({"icon": "?", "title": "Turn decisions into action", "text": "You have no tracked follow-up tasks yet. Add actions to your decision reviews to monitor execution."})

    with open("templates/overview.html", encoding="utf-8-sig") as template_file:
        template = template_file.read()

    return render_template_string(
        template,
        username=session.get("username", "there"),
        total_decisions=total_decisions,
        average_score=average_score,
        high_risk=risk_counts["High"],
        pending_tasks=pending_tasks,
        completed_tasks=completed_tasks,
        total_tasks=total_tasks,
        completion_rate=completion_rate,
        risk_counts=risk_counts,
        risk_percentages=risk_percentages,
        risk_total=risk_total,
        trend_points=trend_points,
        recent_decisions=recent_decisions,
        insights=insights
    )

@app.route("/followup/<int:decision_id>", methods=["GET", "POST"])
@login_required
def followup(decision_id):
    error = ""

    with sqlite3.connect(DATABASE) as conn:
        decision = conn.execute(
            "SELECT decision FROM decision_history WHERE id = ? AND user_id = ?",
            (decision_id, session["user_id"])
        ).fetchone()

    if not decision:
        return "Decision not found.", 404

    if request.method == "POST":
        action = request.form.get("action")

        with sqlite3.connect(DATABASE) as conn:
            if action == "add_task":
                task = request.form.get("task", "").strip()

                if task:
                    conn.execute(
                        "INSERT INTO followup_tasks (decision_id, task) VALUES (?, ?)",
                        (decision_id, task)
                    )
                else:
                    error = "Please enter a task."

            elif action == "update_task":
                task_id = request.form.get("task_id", "")
                status = request.form.get("status", "")
                note = request.form.get("progress_note", "").strip()

                if status not in ("Pending", "Completed"):
                    error = "Invalid task status."
                else:
                    conn.execute(
                        """UPDATE followup_tasks
                           SET status = ?, progress_note = ?
                           WHERE id = ? AND decision_id = ?
                           AND EXISTS (
                               SELECT 1 FROM decision_history
                               WHERE id = ? AND user_id = ?
                           )""",
                        (status, note, task_id, decision_id, decision_id, session["user_id"])
                    )

            conn.commit()

    with sqlite3.connect(DATABASE) as conn:
        tasks = conn.execute(
            """SELECT t.id, t.task, t.status, t.progress_note, t.created_at
               FROM followup_tasks t
               JOIN decision_history d ON t.decision_id = d.id
               WHERE t.decision_id = ? AND d.user_id = ?
               ORDER BY t.id DESC""",
            (decision_id, session["user_id"])
        ).fetchall()

    return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>ProofPilot Follow-Up Tracking</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='proofpilot-theme.css') }}">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
                body {
                    background: #0f172a;
                    color: #f8fafc;
                    font-family: Arial, sans-serif;
                    padding: 30px;
                }
                .container {
                    max-width: 850px;
                    margin: auto;
                }
                .panel {
                    background: #1e293b;
                    padding: 25px;
                    border-radius: 10px;
                    margin: 20px 0;
                }
                input, textarea, select, button {
                    box-sizing: border-box;
                    width: 100%;
                    padding: 12px;
                    margin: 10px 0;
                    border-radius: 6px;
                    font-size: 15px;
                }
                button {
                    background: #2563eb;
                    color: white;
                    border: none;
                    cursor: pointer;
                }
                .error {
                    color: #f87171;
                }
                a {
                    color: #38bdf8;
                }
                .task {
                    border-bottom: 1px solid #475569;
                    padding: 15px 0;
                }

/* ProofPilot AI shared page branding */
.pp-brand {
    text-align: center;
    margin: 0 auto 25px;
    padding: 8px 0 4px;
}
.pp-brand-mark {
    width: 54px;
    height: 54px;
    margin: 0 auto 10px;
    border: 2px solid #2dd4bf;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #2dd4bf;
    font-size: 21px;
    font-weight: 800;
    box-shadow: 0 0 18px rgba(45,212,191,.22);
    animation: ppBrandPulse 3s ease-in-out infinite;
}
.pp-brand-name {
    margin: 0;
    color: #f1f5f9;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: .3px;
}
.pp-brand-name span {
    color: #2dd4bf;
}
.pp-brand-tagline {
    margin-top: 6px;
    color: #94a3b8;
    font-size: 12px;
    letter-spacing: .5px;
}
@keyframes ppBrandPulse {
    0%, 100% {
        box-shadow: 0 0 12px rgba(45,212,191,.16);
    }
    50% {
        box-shadow: 0 0 24px rgba(45,212,191,.38);
    }
}
@media (prefers-reduced-motion: reduce) {
    .pp-brand-mark {
        animation: none;
    }
}


@media (max-width: 600px) {
    body { padding: 16px; overflow-x: hidden; }
    .container { width: 100%; }
    .panel { padding: 18px; margin: 16px 0; }
    h1 { font-size: 25px; line-height: 1.25; }
    h2 { font-size: 19px; }
    input, textarea, select, button {
        font-size: 16px;
        min-height: 46px;
    }
    textarea { min-height: 90px; }
    .pp-brand { margin-bottom: 16px; }
    .pp-brand-name { font-size: 21px; }
}

</style>
        </head>
        <body>

<div class="pp-brand">
    <div class="pp-brand-mark">PP</div>
    <p class="pp-brand-name">ProofPilot <span>AI</span></p>
    <div class="pp-brand-tagline">Make Better Decisions. Build Better Outcomes.</div>
</div>

            <div class="container">
                <h1>Decision Follow-Up Tracking</h1>
                <p><strong>Decision:</strong> {{ decision[0] }}</p>

                <p style="margin:20px 0;">
                    <a href="{{ url_for('decision_review', decision_id=decision_id) }}"
                       style="display:inline-block; background:#2DD4BF; color:#0B1220;
                       padding:12px 20px; border-radius:8px; text-decoration:none;
                       font-weight:bold;">
                        Schedule Decision Review
                    </a>
                </p>

                {% if error %}
                    <p class="error">{{ error }}</p>
                {% endif %}

                <div class="panel">
                    <h2>Add a Follow-Up Task</h2>
                    <form method="POST">
                        <input type="hidden" name="action" value="add_task">
                        <input type="text" name="task" placeholder="Enter an action or task" required>
                        <button type="submit">Add Task</button>
                    </form>
                </div>

                <div class="panel">
                    <h2>My Follow-Up Tasks</h2>
                    {% if tasks %}
                        {% for task in tasks %}
                            <div class="task">
                                <h3>{{ task[1] }}</h3>
                                <p><strong>Status:</strong> {{ task[2] }}</p>
                                <p><strong>Progress Note:</strong> {{ task[3] or "No update yet" }}</p>
                                <form method="POST">
                                    <input type="hidden" name="action" value="update_task">
                                    <input type="hidden" name="task_id" value="{{ task[0] }}">
                                    <label>Update Status</label>
                                    <select name="status">
                                        <option value="Pending" {% if task[2] == "Pending" %}selected{% endif %}>Pending</option>
                                        <option value="Completed" {% if task[2] == "Completed" %}selected{% endif %}>Completed</option>
                                    </select>
                                    <label>Progress Note</label>
                                    <textarea name="progress_note" rows="3">{{ task[3] }}</textarea>
                                    <button type="submit">Save Update</button>
                                </form>
                            </div>
                        {% endfor %}
                    {% else %}
                        <p>No follow-up tasks have been added yet.</p>
                    {% endif %}
                </div>

                <p><a href="/app">Return to ProofPilot Dashboard</a></p>
            </div>
        </body>
        </html>
    """, decision=decision, decision_id=decision_id, tasks=tasks, error=error)





@app.route("/outcome/<int:decision_id>", methods=["GET", "POST"])
@login_required
def decision_outcome(decision_id):
    error = ""
    message = ""

    session.setdefault("auth_csrf_token", secrets.token_hex(32))

    with sqlite3.connect(DATABASE) as conn:
        decision = conn.execute(
            "SELECT decision FROM decision_history WHERE id = ? AND user_id = ?",
            (decision_id, session["user_id"])
        ).fetchone()

    if not decision:
        return "Decision not found.", 404

    if request.method == "POST":
        if not valid_auth_csrf():
            return "Invalid security token. Please refresh and try again.", 400

        expected_outcome = request.form.get("expected_outcome", "").strip()
        actual_outcome = request.form.get("actual_outcome", "").strip()
        outcome_status = request.form.get("outcome_status", "").strip()
        lessons_learned = request.form.get("lessons_learned", "").strip()

        if not actual_outcome:
            error = "Please describe what actually happened."
        elif outcome_status not in (
            "Successful", "Partially Successful", "Unsuccessful"
        ):
            error = "Please select a valid outcome status."
        else:
            with sqlite3.connect(DATABASE) as conn:
                conn.execute("""
                    INSERT INTO decision_outcomes (
                        decision_id, user_id, expected_outcome,
                        actual_outcome, outcome_status, lessons_learned
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(decision_id) DO UPDATE SET
                        expected_outcome = excluded.expected_outcome,
                        actual_outcome = excluded.actual_outcome,
                        outcome_status = excluded.outcome_status,
                        lessons_learned = excluded.lessons_learned,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE decision_outcomes.user_id = excluded.user_id
                """, (
                    decision_id,
                    session["user_id"],
                    expected_outcome,
                    actual_outcome,
                    outcome_status,
                    lessons_learned
                ))
                conn.commit()

            message = "Decision outcome saved successfully."

    with sqlite3.connect(DATABASE) as conn:
        outcome = conn.execute("""
            SELECT expected_outcome, actual_outcome,
                   outcome_status, lessons_learned, created_at
            FROM decision_outcomes
            WHERE decision_id = ? AND user_id = ?
        """, (decision_id, session["user_id"])).fetchone()

    return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Decision Outcome Tracking | ProofPilot AI</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='proofpilot-theme.css') }}">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
                body {
                    background: #0B1220;
                    color: #F1F5F9;
                    font-family: Arial, sans-serif;
                    padding: 30px;
                }
                .container {
                    max-width: 850px;
                    margin: auto;
                }
                .panel {
                    background: #142235;
                    padding: 25px;
                    border-radius: 12px;
                    margin: 20px 0;
                    border: 1px solid #263B50;
                }
                input, textarea, select, button {
                    box-sizing: border-box;
                    width: 100%;
                    padding: 13px;
                    margin: 10px 0 18px;
                    border-radius: 7px;
                    font-size: 15px;
                }
                input, textarea, select {
                    background: #0B1220;
                    color: #F1F5F9;
                    border: 1px solid #475569;
                }
                button {
                    background: #2DD4BF;
                    color: #0B1220;
                    border: none;
                    cursor: pointer;
                    font-weight: bold;
                }
                label {
                    color: #A8BACB;
                    font-weight: bold;
                }
                .success {
                    color: #2DD4BF;
                }
                .error {
                    color: #F87171;
                }
                a {
                    color: #2DD4BF;
                }
                .muted {
                    color: #94A3B8;
                }

/* ProofPilot AI shared page branding */
.pp-brand {
    text-align: center;
    margin: 0 auto 25px;
    padding: 8px 0 4px;
}
.pp-brand-mark {
    width: 54px;
    height: 54px;
    margin: 0 auto 10px;
    border: 2px solid #2dd4bf;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #2dd4bf;
    font-size: 21px;
    font-weight: 800;
    box-shadow: 0 0 18px rgba(45,212,191,.22);
    animation: ppBrandPulse 3s ease-in-out infinite;
}
.pp-brand-name {
    margin: 0;
    color: #f1f5f9;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: .3px;
}
.pp-brand-name span {
    color: #2dd4bf;
}
.pp-brand-tagline {
    margin-top: 6px;
    color: #94a3b8;
    font-size: 12px;
    letter-spacing: .5px;
}
@keyframes ppBrandPulse {
    0%, 100% {
        box-shadow: 0 0 12px rgba(45,212,191,.16);
    }
    50% {
        box-shadow: 0 0 24px rgba(45,212,191,.38);
    }
}
@media (prefers-reduced-motion: reduce) {
    .pp-brand-mark {
        animation: none;
    }
}


@media (max-width: 600px) {
    body { padding: 16px; overflow-x: hidden; }
    .container { width: 100%; }
    .panel { padding: 18px; margin: 16px 0; }
    h1 { font-size: 25px; line-height: 1.25; }
    h2 { font-size: 19px; }
    input, textarea, select, button {
        font-size: 16px;
        min-height: 46px;
    }
    textarea { min-height: 90px; }
    .pp-brand { margin-bottom: 16px; }
    .pp-brand-name { font-size: 21px; }
}

</style>
        </head>
        <body>

<div class="pp-brand">
    <div class="pp-brand-mark">PP</div>
    <p class="pp-brand-name">ProofPilot <span>AI</span></p>
    <div class="pp-brand-tagline">Make Better Decisions. Build Better Outcomes.</div>
</div>

            <div class="container">
                <h1>Decision Outcome Tracking</h1>
                <p class="muted">
                    Measure what happened after making your decision.
                </p>

                <div class="panel">
                    <h2>Your Decision</h2>
                    <p>{{ decision[0] }}</p>
                </div>

                {% if error %}
                    <p class="error">{{ error }}</p>
                {% endif %}

                {% if message %}
                    <p class="success">{{ message }}</p>
                {% endif %}

                <div class="panel">
                    <h2>Record Your Decision Outcome</h2>

                    <form method="POST">
                        <input type="hidden" name="csrf_token"
                               value="{{ csrf_token }}">

                        <label>What outcome did you originally expect?</label>
                        <textarea name="expected_outcome" rows="3"
                            placeholder="Describe what you expected to happen...">{{ outcome[0] if outcome else '' }}</textarea>

                        <label>What actually happened?</label>
                        <textarea name="actual_outcome" rows="4" required
                            placeholder="Describe the actual result...">{{ outcome[1] if outcome else '' }}</textarea>

                        <label>How successful was the decision?</label>
                        <select name="outcome_status" required>
                            <option value="">Select outcome status</option>
                            {% for status in statuses %}
                                <option value="{{ status }}"
                                    {% if outcome and outcome[2] == status %}selected{% endif %}>
                                    {{ status }}
                                </option>
                            {% endfor %}
                        </select>

                        <label>What lessons did you learn?</label>
                        <textarea name="lessons_learned" rows="4"
                            placeholder="What would you repeat or do differently next time?">{{ outcome[3] if outcome else '' }}</textarea>

                        <button type="submit">
                            Save Decision Outcome
                        </button>
                    </form>
                </div>

                {% if outcome %}
                    <div class="panel">
                        <h2>Saved Outcome</h2>
                        <p><strong>Status:</strong> {{ outcome[2] }}</p>
                        <p class="muted">
                            First recorded: {{ outcome[4] }}
                        </p>
                    </div>
                {% endif %}

                <p>
                    <a href="{{ url_for('followup', decision_id=decision_id) }}">
                        Return to Follow-Up Tracking
                    </a>
                </p>
                <p><a href="/app">Return to Dashboard</a></p>
            </div>
        </body>
        </html>
    """,
        decision=decision,
        decision_id=decision_id,
        outcome=outcome,
        error=error,
        message=message,
        statuses=["Successful", "Partially Successful", "Unsuccessful"],
        csrf_token=session["auth_csrf_token"]
    )


@app.route("/review/<int:decision_id>", methods=["GET", "POST"])
@login_required
def decision_review(decision_id):
    from datetime import date

    error = ""
    message = ""

    with sqlite3.connect(DATABASE) as conn:
        decision = conn.execute(
            "SELECT decision FROM decision_history WHERE id = ? AND user_id = ?",
            (decision_id, session["user_id"])
        ).fetchone()

    if not decision:
        return "Decision not found.", 404

    if request.method == "POST":
        if not valid_auth_csrf():
            return "Invalid security token. Please refresh and try again.", 400

        action = request.form.get("action", "")
        review_date = request.form.get("review_date", "").strip()
        review_notes = request.form.get("review_notes", "").strip()

        try:
            date.fromisoformat(review_date)
        except ValueError:
            error = "Please enter a valid review date."

        if not error:
            with sqlite3.connect(DATABASE) as conn:
                if action == "add_review":
                    conn.execute(
                        """INSERT INTO decision_reviews
                           (decision_id, user_id, review_date, review_notes)
                           VALUES (?, ?, ?, ?)""",
                        (decision_id, session["user_id"], review_date, review_notes)
                    )
                    message = "Review reminder created successfully."

                elif action == "update_review":
                    review_id = request.form.get("review_id", "")
                    status = request.form.get("status", "")

                    if status not in ("Upcoming", "Completed"):
                        error = "Invalid review status."
                    else:
                        result = conn.execute(
                            """UPDATE decision_reviews
                               SET review_date = ?, status = ?, review_notes = ?
                               WHERE id = ? AND decision_id = ? AND user_id = ?""",
                            (
                                review_date, status, review_notes,
                                review_id, decision_id, session["user_id"]
                            )
                        )

                        if result.rowcount:
                            message = "Review reminder updated successfully."
                        else:
                            error = "Review reminder not found."

                else:
                    error = "Invalid action."

                conn.commit()

    with sqlite3.connect(DATABASE) as conn:
        reviews = conn.execute(
            """SELECT id, review_date, status, review_notes, created_at
               FROM decision_reviews
               WHERE decision_id = ? AND user_id = ?
               ORDER BY review_date ASC""",
            (decision_id, session["user_id"])
        ).fetchall()

    today = date.today()

    review_items = []
    for item in reviews:
        status = item[2]

        if status != "Completed":
            review_day = date.fromisoformat(item[1])

            if review_day < today:
                status = "Overdue"
            elif review_day == today:
                status = "Due"
            else:
                status = "Upcoming"

        review_items.append({
            "id": item[0],
            "date": item[1],
            "status": status,
            "notes": item[3],
            "created_at": item[4]
        })

    return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Decision Review Reminders - ProofPilot</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='proofpilot-theme.css') }}">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
                body {
                    background: #0B1220;
                    color: #F1F5F9;
                    font-family: Arial, sans-serif;
                    padding: 25px;
                }
                .container { max-width: 850px; margin: auto; }
                .panel {
                    background: #142235;
                    border: 1px solid #294f58;
                    border-radius: 15px;
                    padding: 24px;
                    margin: 22px 0;
                }
                h1, h2 { color: #2DD4BF; }
                label {
                    display: block;
                    margin: 14px 0 7px;
                    color: #A8BACB;
                }
                input, textarea, select {
                    box-sizing: border-box;
                    width: 100%;
                    padding: 12px;
                    border-radius: 8px;
                    border: 1px solid #32616a;
                    background: #10202f;
                    color: #F1F5F9;
                }
                button {
                    background: #2DD4BF;
                    color: #0B1220;
                    border: none;
                    border-radius: 8px;
                    padding: 12px 18px;
                    margin-top: 15px;
                    font-weight: bold;
                    cursor: pointer;
                }
                .review-card {
                    background: #10202f;
                    border: 1px solid #294f58;
                    border-radius: 12px;
                    padding: 18px;
                    margin: 15px 0;
                }
                .badge {
                    display: inline-block;
                    padding: 6px 11px;
                    border-radius: 20px;
                    font-size: 12px;
                    font-weight: bold;
                }
                .Upcoming { color: #2DD4BF; background: #15363a; }
                .Due { color: #E5B76A; background: #382f20; }
                .Overdue { color: #FCA5A5; background: #451f2a; }
                .Completed { color: #86EFAC; background: #17382c; }
                .message { color: #2DD4BF; }
                .error { color: #FCA5A5; }
                a { color: #2DD4BF; text-decoration: none; }
                .muted { color: #94A3B8; }

/* ProofPilot AI shared page branding */
.pp-brand {
    text-align: center;
    margin: 0 auto 25px;
    padding: 8px 0 4px;
}
.pp-brand-mark {
    width: 54px;
    height: 54px;
    margin: 0 auto 10px;
    border: 2px solid #2dd4bf;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #2dd4bf;
    font-size: 21px;
    font-weight: 800;
    box-shadow: 0 0 18px rgba(45,212,191,.22);
    animation: ppBrandPulse 3s ease-in-out infinite;
}
.pp-brand-name {
    margin: 0;
    color: #f1f5f9;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: .3px;
}
.pp-brand-name span {
    color: #2dd4bf;
}
.pp-brand-tagline {
    margin-top: 6px;
    color: #94a3b8;
    font-size: 12px;
    letter-spacing: .5px;
}
@keyframes ppBrandPulse {
    0%, 100% {
        box-shadow: 0 0 12px rgba(45,212,191,.16);
    }
    50% {
        box-shadow: 0 0 24px rgba(45,212,191,.38);
    }
}
@media (prefers-reduced-motion: reduce) {
    .pp-brand-mark {
        animation: none;
    }
}


@media (max-width: 600px) {
    body { padding: 16px; overflow-x: hidden; }
    .container { width: 100%; }
    .panel { padding: 18px; margin: 16px 0; }
    .review-card { padding: 15px; margin: 12px 0; }
    h1 { font-size: 25px; line-height: 1.25; }
    h2 { font-size: 19px; }
    input, textarea, select, button {
        box-sizing: border-box;
        width: 100%;
        font-size: 16px;
        min-height: 46px;
    }
    textarea { min-height: 90px; }
    .pp-brand { margin-bottom: 16px; }
    .pp-brand-name { font-size: 21px; }
}

</style>
        </head>
        <body>

<div class="pp-brand">
    <div class="pp-brand-mark">PP</div>
    <p class="pp-brand-name">ProofPilot <span>AI</span></p>
    <div class="pp-brand-tagline">Make Better Decisions. Build Better Outcomes.</div>
</div>

            <div class="container">
                <h1>Decision Review Reminders</h1>
                <p class="muted">{{ decision[0] }}</p>

                {% if message %}
                    <p class="message">{{ message }}</p>
                {% endif %}
                {% if error %}
                    <p class="error">{{ error }}</p>
                {% endif %}

                <div class="panel">
                    <h2>Schedule a Review</h2>
                    <form method="POST">
                        <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
                        <input type="hidden" name="action" value="add_review">

                        <label>Review Date</label>
                        <input type="date" name="review_date" required>

                        <label>Review Notes</label>
                        <textarea name="review_notes" rows="3"
                            placeholder="What should be reviewed?"></textarea>

                        <button type="submit">Create Review Reminder</button>
                    </form>
                </div>

                <div class="panel">
                    <h2>Scheduled Reviews</h2>

                    {% if review_items %}
                        {% for item in review_items %}
                            <div class="review-card">
                                <h3>{{ item.date }}</h3>
                                <span class="badge {{ item.status }}">{{ item.status }}</span>

                                <form method="POST">
                                    <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
                                    <input type="hidden" name="action" value="update_review">
                                    <input type="hidden" name="review_id" value="{{ item.id }}">

                                    <label>Review Date</label>
                                    <input type="date" name="review_date"
                                        value="{{ item.date }}" required>

                                    <label>Status</label>
                                    <select name="status">
                                        <option value="Upcoming"
                                            {% if item.status != "Completed" %}selected{% endif %}>
                                            Upcoming
                                        </option>
                                        <option value="Completed"
                                            {% if item.status == "Completed" %}selected{% endif %}>
                                            Completed
                                        </option>
                                    </select>

                                    <label>Review Notes</label>
                                    <textarea name="review_notes" rows="3">{{ item.notes }}</textarea>

                                    <button type="submit">Save Review Update</button>
                                </form>
                            </div>
                        {% endfor %}
                    {% else %}
                        <p class="muted">No review reminders have been scheduled yet.</p>
                    {% endif %}
                </div>

                <p><a href="{{ url_for('followup', decision_id=decision_id) }}">Return to Follow-Up Tracking</a></p>
                <p><a href="{{ url_for('decision_memory') }}">Return to Decision Memory</a></p>
            </div>
        </body>
        </html>
    """,
        decision=decision,
        decision_id=decision_id,
        review_items=review_items,
        message=message,
        error=error,
        csrf_token=session["auth_csrf_token"]
    )


@app.route("/insights", methods=["GET", "POST"])
@login_required
def insights():
    import json

    report = ""
    error = ""
    live_patterns = []
    live_opportunities = []
    live_risks = []

    if request.method == "POST":
        if not os.environ.get("SERV_API_KEY"):
            error = "SERV API key is missing. Please set it in PowerShell."
        else:
            try:
                with sqlite3.connect(DATABASE) as conn:
                    decisions = conn.execute(
                        "SELECT decision, analysis, created_at FROM decision_history WHERE user_id = ? ORDER BY id DESC LIMIT 10",
                        (session["user_id"],)
                    ).fetchall()

                if not decisions:
                    error = "No saved decisions are available to analyse yet."
                else:
                    history = [
                        {
                            "decision": row[0],
                            "analysis": row[1][:4000],
                            "date": row[2]
                        }
                        for row in decisions
                    ]

                    client = OpenAI(
                        base_url="https://inference-api.openserv.ai/v1",
                        api_key=os.environ.get("SERV_API_KEY")
                    )

                    response = client.chat.completions.create(
                        model="gpt-5.4-mini",
                        response_format={"type": "json_object"},
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are ProofPilot AI, an objective decision-analysis expert. "
                                    "Analyse the supplied saved decisions and reports. "
                                    "Identify recurring patterns, decision-making strengths, "
                                    "weaknesses, repeated risks, changes in quality scores over time, "
                                    "and practical recommendations. Use only the supplied information. "
                                    "Do not invent facts or claim statistical certainty from limited data. "
                                    "Clearly distinguish observed evidence from possible interpretations. "
                                    "If information is insufficient, say so. "
                                    "Use clear headings and specific examples. "
                                    "Return ONLY one valid JSON object with exactly these keys: "
                                    "overall_patterns, recurring_strengths, recurring_weaknesses, "
                                    "common_risks, quality_score_trends, recommendations, "
                                    "limitations, report. "
                                    "Every value except report must be an array of concise strings. "
                                    "The report value must be a readable Markdown text report, "
                                    "not another JSON object. "
                                    "Use clear section headings in the report. "
                                    "Do not include Markdown code fences around the JSON. "
                                    "Do not omit commas, quotation marks, or closing brackets. "
                                    "Do not truncate the response. "
                                    "Base every finding only on the supplied decisions. "
                                    "If evidence is insufficient, return an empty array for that "
                                    "category and explain the limitation in limitations and report."
                                )
                            },
                            {
                                "role": "user",
                                "content": (
                                    "Analyse these saved ProofPilot AI decisions. "
                                    "Provide: 1. Overall patterns. "
                                    "2. Recurring strengths. "
                                    "3. Recurring weaknesses. "
                                    "4. Common risks. "
                                    "5. Quality score trends, if scores are available. "
                                    "6. Five practical recommendations. "
                                    "7. Important limitations of this analysis.\n\n"
                                    + json.dumps(history, ensure_ascii=False)
                                )
                            }
                        ]
                    )

                    raw_response = response.choices[0].message.content or ""

                    if not raw_response.strip():
                        error = "The AI returned an empty report. Please try again."
                    else:
                        clean_response = raw_response.strip()

                        if clean_response.startswith("```"):
                            lines = clean_response.splitlines()
                            if lines and lines[0].startswith("```"):
                                lines = lines[1:]
                            if lines and lines[-1].strip() == "```":
                                lines = lines[:-1]
                            clean_response = "\\n".join(lines).strip()

                        try:
                            insight_data = json.loads(clean_response)
                        except json.JSONDecodeError:
                            insight_data = None

                        if isinstance(insight_data, dict):
                            def insight_list(key):
                                value = insight_data.get(key, [])
                                if not isinstance(value, list):
                                    return []
                                return [
                                    str(item).strip()
                                    for item in value
                                    if isinstance(item, (str, int, float))
                                    and str(item).strip()
                                ]

                            patterns = insight_list("overall_patterns")
                            strengths = insight_list("recurring_strengths")
                            weaknesses = insight_list("recurring_weaknesses")
                            common_risks = insight_list("common_risks")
                            score_trends = insight_list("quality_score_trends")
                            recommendations = insight_list("recommendations")
                            limitations = insight_list("limitations")

                            live_patterns = patterns + strengths
                            live_opportunities = weaknesses + recommendations
                            live_risks = common_risks + limitations

                            report_parts = []

                            report_sections = [
                                ("Overall Patterns", patterns),
                                ("Recurring Strengths", strengths),
                                ("Recurring Weaknesses", weaknesses),
                                ("Common Risks", common_risks),
                                ("Quality Score Trends", score_trends),
                                ("Practical Recommendations", recommendations),
                                ("Analysis Limitations", limitations),
                            ]

                            for heading, items in report_sections:
                                if items:
                                    report_parts.append(
                                        "## " + heading + "\n\n"
                                        + "\n".join("- " + item for item in items)
                                    )

                            detailed_report = insight_data.get("report", "")
                            if isinstance(detailed_report, str) and detailed_report.strip():
                                report_parts.append(detailed_report.strip())

                            report = "\n\n".join(report_parts)

                            if not report:
                                error = "The AI returned an incomplete report. Please try again."
                        else:
                            error = (
                                "The AI returned an invalid Insights response. "
                                "Please generate the report again."
                            )

            except Exception as e:
                print("AI INSIGHTS ERROR:", repr(e))
                error = "Insights analysis failed: " + str(e)

    return render_template_string('''
        <!DOCTYPE html>
        <html>
        <head>
            <title>ProofPilot AI Decision Insights</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='proofpilot-theme.css') }}">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
* {
    box-sizing: border-box;
}

body {
    margin: 0;
    padding: 38px 24px;
    min-height: 100vh;
    background: #0b1220;
    color: #f1f5f9;
    font-family: Arial, sans-serif;
    line-height: 1.7;
}

.container {
    max-width: 1150px;
    margin: auto;
}

h1 {
    color: #f1f5f9;
    font-size: 34px;
    letter-spacing: -.8px;
    margin-bottom: 8px;
}

h2 {
    color: #2dd4bf;
    font-size: 21px;
}

.container > p {
    color: #94a3b8;
    margin-bottom: 28px;
}

.container > div[style*="width:100%"] {
    border-color: #294052 !important;
    box-shadow: 0 12px 35px rgba(0,0,0,.25);
}

.card {
    background: linear-gradient(145deg, #172b38, #142235);
    border: 1px solid #294052;
    padding: 28px;
    border-radius: 18px;
    margin-top: 24px;
    box-shadow: 0 12px 30px rgba(0,0,0,.2);
}

.card h2 {
    margin-top: 0;
    color: #2dd4bf;
}

.card p {
    color: #a8bacb;
}

button {
    background: linear-gradient(135deg, #0f766e, #2dd4bf);
    color: #071923;
    border: none;
    padding: 14px 24px;
    border-radius: 10px;
    cursor: pointer;
    font-size: 15px;
    font-weight: 700;
    transition: transform .2s, box-shadow .2s;
}

button:hover {
    transform: translateY(-2px);
    box-shadow: 0 7px 22px rgba(45,212,191,.22);
}

button:focus-visible,
a:focus-visible {
    outline: 2px solid #2dd4bf;
    outline-offset: 4px;
}

.memory-match-card {
    margin: 18px 0;
    padding: 22px;
    border: 1px solid #294f58;
    border-radius: 15px;
    background: linear-gradient(135deg, #142235, #10202f);
}

.match-score-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 12px;
}

.match-score-label {
    color: #94a3b8;
    font-size: 13px;
    font-weight: 600;
}

.match-percentage {
    font-size: 27px;
    font-weight: 800;
}

.match-percentage.high {
    color: #2dd4bf;
}

.match-percentage.medium {
    color: #e5b76a;
}

.match-percentage.low {
    color: #94a3b8;
}

.match-meter {
    width: 100%;
    height: 10px;
    overflow: hidden;
    border-radius: 20px;
    background: #26384a;
    margin-bottom: 18px;
}

.match-meter-fill {
    height: 100%;
    border-radius: 20px;
    transition: width .4s ease;
}

.match-meter-fill.high {
    background: #2dd4bf;
}

.match-meter-fill.medium {
    background: #e5b76a;
}

.match-meter-fill.low {
    background: #64748b;
}
.sorting-panel {
    margin-top: 22px;
    padding: 20px;
    border: 1px solid #294f58;
    border-radius: 15px;
    background: linear-gradient(135deg, #102b35, #142235);
}

.sorting-heading {
    color: #2dd4bf;
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 5px;
}

.sorting-description {
    color: #94a3b8;
    font-size: 13px;
    margin-bottom: 15px;
}

.sorting-options {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
}

.sort-option {
    display: block;
    padding: 13px 10px;
    border: 1px solid #294052;
    border-radius: 11px;
    background: #0b1726;
    color: #a8bacb;
    text-align: center;
    cursor: pointer;
    transition: all .2s;
}

.sort-option:hover {
    border-color: #2dd4bf;
    color: #f1f5f9;
}

.sort-option:has(input:checked) {
    border-color: #2dd4bf;
    background: rgba(45,212,191,.12);
    color: #5eead4;
    box-shadow: 0 0 0 1px rgba(45,212,191,.2);
}

.sort-option input {
    width: auto;
    margin: 0 5px 0 0;
    accent-color: #2dd4bf;
    vertical-align: middle;
}

.sort-option span {
    font-size: 13px;
    font-weight: 700;
}

@media (max-width: 700px) {
    .sorting-options {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

.report {
    white-space: normal;
    overflow-wrap: anywhere;
    color: #e2e8f0;
    line-height: 1.65;
    font-size: 15px;
    background: #0b1726;
    border: 1px solid #294052;
    border-radius: 12px;
    padding: 22px;
}

.report p {
    margin: 0 0 12px;
    line-height: 1.65;
}

.report h2,
.report h3,
.report h4 {
    color: #2dd4bf;
    line-height: 1.35;
    margin: 20px 0 9px;
}

.report ul,
.report ol {
    margin: 7px 0 14px;
    padding-left: 25px;
}

.report li {
    margin-bottom: 5px;
    line-height: 1.55;
}

.report blockquote {
    margin: 12px 0;
    padding: 10px 14px;
    border-left: 3px solid #2dd4bf;
    background: #142235;
    border-radius: 6px;
}

.error,
.card.error {
    color: #fecaca;
    background: rgba(127,29,29,.18);
    border: 1px solid #7f1d1d;
    padding: 14px 18px;
    border-radius: 10px;
}

a {
    color: #2dd4bf;
    text-decoration: none;
}

a:hover {
    color: #99f6e4;
    text-decoration: underline;
}

@media (max-width: 650px) {
    body {
        padding: 24px 14px;
    }

    h1 {
        font-size: 26px;
    }

    .card {
        padding: 19px;
    }

    .report {
        padding: 15px;
        font-size: 14px;
    }
}

@media print {
    body {
        background: white;
        color: black;
    }

    .card, .report {
        background: white;
        color: black;
        border: 1px solid #ddd;
        box-shadow: none;
    }

    h1, h2 {
        color: black;
    }

    button {
        display: none;
    }
}

/* ProofPilot AI shared page branding */
.pp-brand {
    text-align: center;
    margin: 0 auto 25px;
    padding: 8px 0 4px;
}
.pp-brand-mark {
    width: 54px;
    height: 54px;
    margin: 0 auto 10px;
    border: 2px solid #2dd4bf;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #2dd4bf;
    font-size: 21px;
    font-weight: 800;
    box-shadow: 0 0 18px rgba(45,212,191,.22);
    animation: ppBrandPulse 3s ease-in-out infinite;
}
.pp-brand-name {
    margin: 0;
    color: #f1f5f9;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: .3px;
}
.pp-brand-name span {
    color: #2dd4bf;
}
.pp-brand-tagline {
    margin-top: 6px;
    color: #94a3b8;
    font-size: 12px;
    letter-spacing: .5px;
}
@keyframes ppBrandPulse {
    0%, 100% {
        box-shadow: 0 0 12px rgba(45,212,191,.16);
    }
    50% {
        box-shadow: 0 0 24px rgba(45,212,191,.38);
    }
}
@media (prefers-reduced-motion: reduce) {
    .pp-brand-mark {
        animation: none;
    }
}


/* Shared ProofPilot navigation */
body {
    padding-left: 285px !important;
}
.pp-brand {
    display: none !important;
}
.sidebar {
    position: fixed;
    top: 0;
    left: 0;
    bottom: 0;
    width: 260px;
    padding: 28px 18px;
    background: #101c2d;
    border-right: 1px solid #26394d;
    z-index: 1000;
    overflow-y: auto;
}
.sidebar-brand {
    color: #f1f5f9;
    font-size: 22px;
    font-weight: 800;
    margin: 0 0 30px 8px;
}
.sidebar-brand span { color: #2dd4bf; }
.sidebar-label {
    margin: 24px 10px 10px;
    color: #718096;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}
.sidebar a {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 11px;
    margin: 4px 0;
    border-radius: 10px;
    color: #a8b6c8;
    text-decoration: none;
    font-size: 13px;
    font-weight: 600;
    transition: background .18s ease, color .18s ease;
}
.sidebar a:hover,
.sidebar a.active {
    color: #5eead4;
    background: rgba(45, 212, 191, .12);
}
.nav-badge {
    width: 32px;
    height: 32px;
    flex: 0 0 32px;
    display: grid;
    place-items: center;
    border-radius: 9px;
    background: #1b2b40;
    border: 1px solid #2b4057;
    color: #a8c1d4;
}
.nav-badge svg {
    width: 17px;
    height: 17px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.7;
    stroke-linecap: round;
    stroke-linejoin: round;
}
.sidebar a.active .nav-badge {
    color: #5eead4;
    background: rgba(45, 212, 191, .13);
    border-color: rgba(45, 212, 191, .28);
}
.theme-toggle {
    width: 100%;
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 0 0 22px;
    padding: 11px 12px;
    border: 1px solid #2b4057;
    border-radius: 10px;
    background: #17263a;
    color: #dbe7f2;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
}
.theme-toggle svg {
    width: 17px;
    height: 17px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.8;
}
.sidebar-toggle {
    display: none;
    position: fixed;
    top: 14px;
    left: 14px;
    z-index: 1102;
    width: 44px;
    height: 44px;
    border: 1px solid #2b4057;
    border-radius: 12px;
    background: #101c2d;
    color: #e2e8f0;
    font-size: 22px;
    cursor: pointer;
}
.sidebar-backdrop { display: none; }
@media (max-width: 760px) {
    body {
        padding: 78px 14px 24px !important;
    }
    .sidebar {
        width: 270px;
        transform: translateX(-105%);
        transition: transform .24s ease;
        z-index: 1101;
    }
    .sidebar.open { transform: translateX(0); }
    .sidebar-toggle { display: block; }
    .sidebar-backdrop.show {
        display: block;
        position: fixed;
        inset: 0;
        z-index: 1100;
        background: rgba(2, 6, 23, .65);
    }
}

/* Shared ProofPilot light theme */
html[data-theme="light"] body {
    background: #f4f7fb !important;
    color: #172033 !important;
}
html[data-theme="light"] .sidebar {
    background: #ffffff !important;
    border-right-color: #e2e8f0 !important;
    box-shadow: 4px 0 22px rgba(15, 23, 42, .05);
}
html[data-theme="light"] .sidebar-brand,
html[data-theme="light"] h1,
html[data-theme="light"] .settings-card h2 {
    color: #172033 !important;
}
html[data-theme="light"] .sidebar a { color: #475569 !important; }
html[data-theme="light"] .sidebar a:hover,
html[data-theme="light"] .sidebar a.active {
    color: #0f766e !important;
    background: #e6f7f4 !important;
}
html[data-theme="light"] .nav-badge {
    background: #f1f5f9 !important;
    border-color: #dbe3ec !important;
    color: #475569 !important;
}
html[data-theme="light"] .theme-toggle {
    background: #f1f5f9 !important;
    color: #334155 !important;
    border-color: #dbe3ec !important;
}
html[data-theme="light"] .sidebar-toggle {
    background: #ffffff !important;
    color: #172033 !important;
    border-color: #dbe3ec !important;
}
html[data-theme="light"] .settings-card,
html[data-theme="light"] .profile-container,
html[data-theme="light"] .panel,
html[data-theme="light"] .card,
html[data-theme="light"] .memory-stat-card,
html[data-theme="light"] .memory-stat-panel,
html[data-theme="light"] .memory-timeline-panel,
html[data-theme="light"] .sorting-panel,
html[data-theme="light"] .live-insight-panel {
    background: #ffffff !important;
    color: #334155 !important;
    border-color: #e2e8f0 !important;
    box-shadow: 0 8px 24px rgba(15, 23, 42, .05) !important;
}
html[data-theme="light"] label,
html[data-theme="light"] p,
html[data-theme="light"] .field-label,
html[data-theme="light"] .field-value,
html[data-theme="light"] .sorting-description {
    color: #475569;
}
html[data-theme="light"] input,
html[data-theme="light"] select,
html[data-theme="light"] textarea {
    background: #ffffff !important;
    color: #172033 !important;
    border-color: #cbd5e1 !important;
}
html[data-theme="light"] a { color: #0f766e; }


/* =========================================
   PROOFPILOT CLEAN WHITE LIGHT MODE
   ========================================= */

html[data-theme="light"],
html[data-theme="light"] body {
    background: #ffffff !important;
    color: #171717 !important;
}

/* Main application surfaces */
html[data-theme="light"] main,
html[data-theme="light"] .main-content,
html[data-theme="light"] .container,
html[data-theme="light"] .content {
    background: #ffffff !important;
    color: #171717 !important;
}

/* Sidebar and navigation */
html[data-theme="light"] .sidebar {
    background: #ffffff !important;
    border-right-color: #e5e5e5 !important;
    box-shadow: none !important;
}

html[data-theme="light"] .sidebar a {
    color: #404040 !important;
}

html[data-theme="light"] .sidebar a:hover,
html[data-theme="light"] .sidebar a.active {
    background: #f5f5f5 !important;
    color: #171717 !important;
}

/* Headings */
html[data-theme="light"] h1,
html[data-theme="light"] h2,
html[data-theme="light"] h3,
html[data-theme="light"] h4,
html[data-theme="light"] h5,
html[data-theme="light"] h6,
html[data-theme="light"] strong {
    color: #171717 !important;
}

/* Normal text */
html[data-theme="light"] p,
html[data-theme="light"] li,
html[data-theme="light"] label,
html[data-theme="light"] .field-label,
html[data-theme="light"] .field-value,
html[data-theme="light"] .sorting-description {
    color: #444444 !important;
}

/* Cards, panels and content containers */
html[data-theme="light"] .card,
html[data-theme="light"] .panel,
html[data-theme="light"] .chart-card,
html[data-theme="light"] .settings-card,
html[data-theme="light"] .profile-container,
html[data-theme="light"] .memory-stat-card,
html[data-theme="light"] .memory-stat-panel,
html[data-theme="light"] .memory-timeline-panel,
html[data-theme="light"] .sorting-panel,
html[data-theme="light"] .live-insight-panel,
html[data-theme="light"] .decision-composer,
html[data-theme="light"] .score-summary {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04) !important;
}

/* Form controls */
html[data-theme="light"] input,
html[data-theme="light"] textarea,
html[data-theme="light"] select {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #d4d4d4 !important;
}

html[data-theme="light"] input::placeholder,
html[data-theme="light"] textarea::placeholder {
    color: #888888 !important;
}

/* Small controls */
html[data-theme="light"] .theme-toggle,
html[data-theme="light"] .sidebar-toggle,
html[data-theme="light"] .composer-icon-button,
html[data-theme="light"] .composer-preview {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
}

/* Analysis and code surfaces */
html[data-theme="light"] .analysis,
html[data-theme="light"] .analysis p,
html[data-theme="light"] .analysis li {
    color: #333333 !important;
}

html[data-theme="light"] .analysis code,
html[data-theme="light"] .analysis blockquote {
    background: #f5f5f5 !important;
    color: #222222 !important;
}

/* Mobile dashboard */
html[data-theme="light"] .dashboard-mobile-header {
    background: #ffffff !important;
    border-bottom-color: #e5e5e5 !important;
}

html[data-theme="light"] .dashboard-mobile-avatar-initial {
    background: #f5f5f5 !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
}

</style>
        </head>
        <body>
<button class="sidebar-toggle" id="sidebarToggle" type="button" aria-label="Open navigation">&#9776;</button>
<div class="sidebar-backdrop" id="sidebarBackdrop"></div>
<nav class="sidebar" id="proofpilotSidebar" aria-label="Main navigation">
<div class="sidebar-brand">ProofPilot <span>AI</span></div>
<button class="theme-toggle" type="button" data-theme-toggle aria-label="Switch to light mode">
<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42"/></svg>
<span data-theme-label>Switch to light mode</span></button>
<div class="sidebar-label">Workspace</div>
<a href="/overview" class="{{ 'active' if request.path == '/overview' else '' }}"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12 12 4l9 8"/><path d="M5.5 10.5V20h13v-9.5"/><path d="M9 20v-6h6v6"/></svg></span><span>Overview</span></a>
<a href="/dashboard"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="5" rx="2"/><rect x="13" y="10" width="8" height="11" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/></svg></span><span>Dashboard</span></a>
<a href="/app"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 3.5h7l5 5V20a1.5 1.5 0 0 1-1.5 1.5h-10A1.5 1.5 0 0 1 6 20V5a1.5 1.5 0 0 1 1-1.5Z"/><path d="M14 3.5V9h5M12 12v6m-3-3h6"/></svg></span><span>New Decision</span></a>
<a href="/compare"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 11a8.5 8.5 0 1 1 2.2 6.2"/><path d="M3 4.5v6h6"/><path d="M12 7v5l3.5 2"/></svg></span><span>Decision History</span></a>
<a href="/memory"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="5" r="2.2"/><circle cx="5" cy="18" r="2.2"/><circle cx="19" cy="18" r="2.2"/><circle cx="12" cy="13" r="2.2"/><path d="M12 7.2v3.6M10.2 14.3l-3.4 2.4m7-2.4 3.4 2.4"/></svg></span><span>AI Decision Memory</span></a>
<a href="/insights" class="active" aria-current="page"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 20.5h18"/><rect x="5" y="11" width="3.5" height="7" rx="1"/><rect x="10.3" y="6.5" width="3.5" height="11.5" rx="1"/><rect x="15.6" y="3" width="3.5" height="15" rx="1"/></svg></span><span>Insights</span></a>
<div class="sidebar-label">Account</div>
<a href="/profile"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="8" r="3.5"/><path d="M4.5 20a7.5 7.5 0 0 1 15 0"/></svg></span><span>Profile</span></a>
<a href="/settings"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 8.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7Z"/><path d="m19.2 13.7 1.1.9-1.5 2.6-1.4-.5a7.8 7.8 0 0 1-1.8 1l-.3 1.5h-3l-.3-1.5a7.8 7.8 0 0 1-1.8-1l-1.4.5-1.5-2.6 1.1-.9a7.5 7.5 0 0 1 0-2l-1.1-.9 1.5-2.6 1.4.5a7.8 7.8 0 0 1 1.8-1l.3-1.5h3l.3 1.5a7.8 7.8 0 0 1 1.8 1l1.4-.5 1.5 2.6-1.1.9a7.5 7.5 0 0 1 0 2Z"/></svg></span><span>Settings</span></a>
<a href="/logout"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 17l5-5-5-5M15 12H3"/><path d="M12 3h6a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-6"/></svg></span><span>Logout</span></a>
</nav>


<div class="pp-brand">
    <div class="pp-brand-mark">PP</div>
    <p class="pp-brand-name">ProofPilot <span>AI</span></p>
    <div class="pp-brand-tagline">Make Better Decisions. Build Better Outcomes.</div>
</div>

            <div class="container">
                <h1>AI Decision Insights</h1>
                <p>
                    Discover patterns, recurring risks, and opportunities
                    for improvement across your saved decisions.
                </p>

                <style>
                    .live-insights-grid {
                        display: grid;
                        grid-template-columns: repeat(3, minmax(0, 1fr));
                        gap: 20px;
                        margin: 30px 0;
                    }
                    .live-insight-panel {
                        position: relative;
                        min-width: 0;
                        overflow: hidden;
                        background: linear-gradient(145deg, #142235, #0d192a);
                        border: 1px solid #293b56;
                        border-radius: 18px;
                        padding: 21px;
                        box-shadow: 0 12px 35px rgba(0,0,0,.2);
                    }
                    .live-panel-heading {
                        display: flex;
                        justify-content: space-between;
                        align-items: center;
                        gap: 10px;
                    }
                    .live-panel-heading h2 {
                        margin: 0;
                        font-size: 18px;
                    }
                    .live-status {
                        display: inline-flex;
                        align-items: center;
                        gap: 7px;
                        color: #2DD4BF;
                        font-size: 10px;
                        font-weight: bold;
                        letter-spacing: 1.3px;
                    }
                    .live-dot {
                        width: 8px;
                        height: 8px;
                        border-radius: 50%;
                        background: #2DD4BF;
                        box-shadow: 0 0 12px #2DD4BF;
                        animation: livePulse 1.5s infinite;
                    }
                    .visual-stage {
                        height: 150px;
                        position: relative;
                        overflow: hidden;
                        margin: 20px 0;
                        border-radius: 12px;
                        background: rgba(4,12,25,.65);
                        border: 1px solid rgba(148,163,184,.12);
                    }
                    .patterns .visual-stage {
                        background-image:
                            linear-gradient(rgba(45,212,191,.09) 1px, transparent 1px),
                            linear-gradient(90deg, rgba(45,212,191,.09) 1px, transparent 1px);
                        background-size: 22px 22px;
                    }
                    .scan-line {
                        position: absolute;
                        left: 0;
                        right: 0;
                        height: 2px;
                        background: #2DD4BF;
                        box-shadow: 0 0 14px 3px rgba(45,212,191,.65);
                        animation: scanMove 3s linear infinite;
                    }
                    .signal {
                        position: absolute;
                        width: 9px;
                        height: 9px;
                        border-radius: 50%;
                        background: #2DD4BF;
                        box-shadow: 0 0 14px #2DD4BF;
                        animation: signalPulse 2s infinite;
                    }
                    .signal.s1 { left: 18%; top: 30%; }
                    .signal.s2 { left: 48%; top: 65%; animation-delay: .5s; }
                    .signal.s3 { left: 78%; top: 25%; animation-delay: 1s; }
                    .signal.s4 { left: 70%; top: 78%; animation-delay: 1.4s; }
                    .radar {
                        position: absolute;
                        width: 125px;
                        height: 125px;
                        left: 50%;
                        top: 50%;
                        transform: translate(-50%, -50%);
                        border: 1px solid rgba(229,183,106,.5);
                        border-radius: 50%;
                        background: repeating-radial-gradient(circle, transparent 0 20px, rgba(229,183,106,.17) 21px 22px);
                    }
                    .radar::before {
                        content: "";
                        position: absolute;
                        inset: 0;
                        border-radius: 50%;
                        background: conic-gradient(from 0deg, transparent 0deg, rgba(229,183,106,.55) 55deg, transparent 75deg);
                        animation: radarSpin 3s linear infinite;
                    }
                    .radar-point {
                        position: absolute;
                        width: 8px;
                        height: 8px;
                        border-radius: 50%;
                        background: #E5B76A;
                        box-shadow: 0 0 13px #E5B76A;
                        animation: signalPulse 1.8s infinite;
                    }
                    .radar-point.p1 { left: 28%; top: 30%; }
                    .radar-point.p2 { left: 65%; top: 55%; animation-delay: .7s; }
                    .radar-point.p3 { left: 45%; top: 76%; animation-delay: 1.2s; }
                    .risk-wave {
                        position: absolute;
                        width: 65px;
                        height: 65px;
                        left: 50%;
                        top: 50%;
                        transform: translate(-50%, -50%);
                        border: 2px solid rgba(248,113,113,.8);
                        border-radius: 50%;
                        animation: riskExpand 2.5s ease-out infinite;
                    }
                    .risk-wave:nth-child(2) { animation-delay: .8s; }
                    .risk-wave:nth-child(3) { animation-delay: 1.6s; }
                    .risk-core {
                        position: absolute;
                        left: 50%;
                        top: 50%;
                        transform: translate(-50%, -50%);
                        color: #F87171;
                        font-size: 30px;
                        text-shadow: 0 0 18px rgba(248,113,113,.8);
                        animation: livePulse 1.5s infinite;
                    }
                    .live-insight-panel ul {
                        padding-left: 20px;
                        color: #cbd5e1;
                        line-height: 1.7;
                    }
                    .live-insight-panel li { margin-bottom: 12px; }
                    .live-insight-empty {
                        color: #94A3B8;
                        font-size: 13px;
                    }
                    .patterns { border-top: 3px solid #2DD4BF; }
                    .opportunities { border-top: 3px solid #E5B76A; }
                    .risks { border-top: 3px solid #F87171; }


                    /* Neural network pattern animation */
                    .patterns .visual-stage::before {
                        content: "";
                        position: absolute;
                        inset: 0;
                        background:
                            linear-gradient(28deg, transparent 49.5%, rgba(45,212,191,.35) 50%, transparent 50.5%),
                            linear-gradient(-25deg, transparent 49.5%, rgba(45,212,191,.25) 50%, transparent 50.5%);
                        background-size: 100% 100%;
                        animation: networkFlow 4s linear infinite;
                    }
                    .patterns .visual-stage::after {
                        content: "";
                        position: absolute;
                        left: 8%;
                        top: 45%;
                        width: 85%;
                        color: #2DD4BF;
                        font-size: 20px;
                        letter-spacing: 22px;
                        white-space: nowrap;
                        opacity: .8;
                        animation: arrowFlow 4s linear infinite;
                    }

                    /* Opportunity radar signal effects */
                    .opportunities .visual-stage {
                        background: radial-gradient(circle, rgba(229,183,106,.09), rgba(4,12,25,.85) 70%);
                    }
                    .radar {
                        box-shadow: 0 0 25px rgba(229,183,106,.08);
                    }
                    .radar-point {
                        z-index: 2;
                    }

                    /* Risk monitoring scanner */
                    .risks .visual-stage {
                        background:
                            repeating-linear-gradient(
                                0deg,
                                rgba(248,113,113,.035) 0px,
                                rgba(248,113,113,.035) 1px,
                                transparent 1px,
                                transparent 12px
                            ),
                            rgba(4,12,25,.85);
                    }
                    .risks .visual-stage::before {
                        content: "";
                        position: absolute;
                        left: 0;
                        right: 0;
                        top: 0;
                        height: 3px;
                        background: #F87171;
                        box-shadow: 0 0 16px 4px rgba(248,113,113,.55);
                        animation: riskScan 3s ease-in-out infinite alternate;
                    }
                    .risks .visual-stage::after {
                        content: "";
                        position: absolute;
                        left: 12%;
                        right: 12%;
                        bottom: 22px;
                        height: 5px;
                        border-radius: 10px;
                        background: linear-gradient(
                            90deg,
                            #7f1d1d 0%,
                            #F87171 45%,
                            #7f1d1d 100%
                        );
                        background-size: 200% 100%;
                        animation: riskTrack 2.5s linear infinite;
                        box-shadow: 0 0 12px rgba(248,113,113,.45);
                    }

                    @keyframes networkFlow {
                        0% { opacity: .25; transform: translateX(-8px); }
                        50% { opacity: .8; }
                        100% { opacity: .25; transform: translateX(8px); }
                    }
                    @keyframes arrowFlow {
                        0% { transform: translateX(-18px); opacity: .2; }
                        50% { opacity: .9; }
                        100% { transform: translateX(18px); opacity: .2; }
                    }
                    @keyframes riskScan {
                        from { top: 0; opacity: .4; }
                        to { top: calc(100% - 3px); opacity: 1; }
                    }
                    @keyframes riskTrack {
                        from { background-position: 100% 0; }
                        to { background-position: -100% 0; }
                    }


                    /* Connect visual activity to actual AI finding counts */
                    .live-insight-panel[data-findings="0"] .visual-stage {
                        opacity: .45;
                    }

                    .live-insight-panel[data-findings]:not([data-findings="0"]) .visual-stage {
                        opacity: 1;
                    }

                    .patterns[data-findings="1"] .signal,
                    .patterns[data-findings="2"] .signal {
                        animation-duration: 2.8s;
                    }

                    .patterns[data-findings="3"] .signal,
                    .patterns[data-findings="4"] .signal,
                    .patterns[data-findings="5"] .signal {
                        animation-duration: 1.8s;
                    }

                    .opportunities[data-findings="1"] .radar {
                        animation-duration: 7s;
                    }

                    .opportunities[data-findings="2"] .radar,
                    .opportunities[data-findings="3"] .radar {
                        animation-duration: 5s;
                    }

                    .opportunities[data-findings="4"] .radar,
                    .opportunities[data-findings="5"] .radar {
                        animation-duration: 3.5s;
                    }

                    .risks[data-findings="1"] .risk-wave {
                        animation-duration: 3.5s;
                    }

                    .risks[data-findings="2"] .risk-wave,
                    .risks[data-findings="3"] .risk-wave {
                        animation-duration: 2.5s;
                    }

                    .risks[data-findings="4"] .risk-wave,
                    .risks[data-findings="5"] .risk-wave {
                        animation-duration: 1.8s;
                    }

                    @keyframes livePulse {
                        0%, 100% { opacity: 1; }
                        50% { opacity: .4; }
                    }
                    @keyframes scanMove {
                        0% { top: 0; }
                        100% { top: 100%; }
                    }
                    @keyframes signalPulse {
                        0%, 100% { transform: scale(.75); opacity: .6; }
                        50% { transform: scale(1.5); opacity: 1; }
                    }
                    @keyframes radarSpin {
                        to { transform: rotate(360deg); }
                    }
                    @keyframes riskExpand {
                        0% { width: 20px; height: 20px; opacity: .9; }
                        100% { width: 140px; height: 140px; opacity: 0; }
                    }
                    @media (max-width: 850px) {
                        .live-insights-grid { grid-template-columns: 1fr; }
                    }
                    @media (max-width: 480px) {
                        .live-insight-panel { padding: 16px; }
                    }
                    @media (prefers-reduced-motion: reduce) {
                        .live-insight-panel *,
                        .live-insight-panel *::before {
                            animation: none !important;
                        }
                    }

    /* AI INSIGHTS LIGHT VISUAL CONTRAST FIX */
    html[data-theme="light"] .live-insight-panel .visual-stage {
        background-color: #f1f5f9 !important;
        border: 1px solid #cbd5e1 !important;
        opacity: 1 !important;
    }
    html[data-theme="light"] .patterns .visual-stage {
        background-color: #ecfdf5 !important;
        background-image:
            linear-gradient(rgba(13,148,136,.18) 1px, transparent 1px),
            linear-gradient(90deg, rgba(13,148,136,.18) 1px, transparent 1px) !important;
        background-size: 22px 22px !important;
    }
    html[data-theme="light"] .opportunities .visual-stage {
        background: radial-gradient(circle, #fef3c7, #fff7ed) !important;
    }
    html[data-theme="light"] .risks .visual-stage {
        background: repeating-linear-gradient(
            0deg, rgba(220,38,38,.08) 0px, rgba(220,38,38,.08) 1px,
            transparent 1px, transparent 12px
        ), #fff1f2 !important;
    }
    html[data-theme="light"] .patterns .scan-line,
    html[data-theme="light"] .patterns .signal {
        background: #0f766e !important;
        box-shadow: 0 0 12px rgba(15,118,110,.8) !important;
    }
    html[data-theme="light"] .opportunities .radar {
        border-color: #b45309 !important;
        background-color: rgba(255,255,255,.35) !important;
        box-shadow: 0 0 22px rgba(180,83,9,.25) !important;
    }
    html[data-theme="light"] .opportunities .radar-point {
        background: #b45309 !important;
        box-shadow: 0 0 10px rgba(180,83,9,.7) !important;
    }
    html[data-theme="light"] .risks .risk-wave {
        border-color: #dc2626 !important;
        box-shadow: 0 0 12px rgba(220,38,38,.35) !important;
    }
    html[data-theme="light"] .risks .risk-core {
        color: #b91c1c !important;
        text-shadow: 0 0 12px rgba(220,38,38,.3) !important;
    }
    html[data-theme="light"] .live-insight-panel[data-findings="0"] .visual-stage {
        opacity: 1 !important;
    }

    /* AI INSIGHTS GENERATION CARD AND REPORT: LIGHT MODE */
    html[data-theme="light"] .card {
        background: #ffffff !important;
        background-image: none !important;
        color: #334155 !important;
        border: 1px solid #e2e8f0 !important;
        box-shadow: 0 8px 24px rgba(15, 23, 42, .06) !important;
    }

    html[data-theme="light"] .card h2 {
        color: #0f766e !important;
    }

    html[data-theme="light"] .card p {
        color: #475569 !important;
    }

    html[data-theme="light"] .card button {
        background: #0f766e !important;
        color: #ffffff !important;
        border: 1px solid #0f766e !important;
    }

    html[data-theme="light"] .card button:hover {
        background: #115e59 !important;
        border-color: #115e59 !important;
    }

    html[data-theme="light"] .card .report,
    html[data-theme="light"] .report {
        background: #ffffff !important;
        background-image: none !important;
        color: #334155 !important;
        border: 1px solid #e2e8f0 !important;
    }

    html[data-theme="light"] .report *,
    html[data-theme="light"] .report p,
    html[data-theme="light"] .report li {
        color: #334155 !important;
    }

    html[data-theme="light"] .report h1,
    html[data-theme="light"] .report h2,
    html[data-theme="light"] .report h3,
    html[data-theme="light"] .report h4 {
        color: #0f766e !important;
    }

</style>

                <div class="live-insights-grid">
                    <section class="live-insight-panel patterns" data-findings="{{ live_patterns|length }}">
                        <div class="live-panel-heading">
                            <h2>Live Patterns</h2>
                            <span class="live-status"><span class="live-dot"></span> LIVE</span>
                        </div>
                        <div class="visual-stage">
                            <div class="scan-line"></div>
                            <span class="signal s1"></span>
                            <span class="signal s2"></span>
                            <span class="signal s3"></span>
                            <span class="signal s4"></span>
                        </div>
                        {% if live_patterns %}
                            <ul>
                                {% for item in live_patterns %}
                                    <li>{{ item }}</li>
                                {% endfor %}
                            </ul>
                        {% else %}
                            <p class="live-insight-empty">Awaiting AI analysis. Generate insights to identify patterns in your saved decisions.</p>
                        {% endif %}
                    </section>

                    <section class="live-insight-panel opportunities" data-findings="{{ live_opportunities|length }}">
                        <div class="live-panel-heading">
                            <h2>Live Opportunities</h2>
                            <span class="live-status"><span class="live-dot"></span> LIVE</span>
                        </div>
                        <div class="visual-stage">
                            <div class="radar">
                                <span class="radar-point p1"></span>
                                <span class="radar-point p2"></span>
                                <span class="radar-point p3"></span>
                            </div>
                        </div>
                        {% if live_opportunities %}
                            <ul>
                                {% for item in live_opportunities %}
                                    <li>{{ item }}</li>
                                {% endfor %}
                            </ul>
                        {% else %}
                            <p class="live-insight-empty">Opportunity radar is waiting for AI analysis of your saved decisions.</p>
                        {% endif %}
                    </section>

                    <section class="live-insight-panel risks" data-findings="{{ live_risks|length }}">
                        <div class="live-panel-heading">
                            <h2>Live Risks</h2>
                            <span class="live-status"><span class="live-dot"></span> LIVE</span>
                        </div>
                        <div class="visual-stage">
                            <div class="risk-wave"></div>
                            <div class="risk-wave"></div>
                            <div class="risk-wave"></div>
                            <div class="risk-core">!</div>
                        </div>
                        {% if live_risks %}
                            <ul>
                                {% for item in live_risks %}
                                    <li>{{ item }}</li>
                                {% endfor %}
                            </ul>
                        {% else %}
                            <p class="live-insight-empty">Risk monitor is waiting for AI analysis to identify recurring risks.</p>
                        {% endif %}
                    </section>
                </div>

                <div class="card">
                    <h2>Analyse Your Decision History</h2>
                    <p>
                        ProofPilot AI will examine your 10 most recent
                        saved decisions and their reports.
                    </p>
                    <form method="POST">
                        <button type="submit">Generate AI Insights</button>
                    </form>
                </div>

                {% if error %}
                    <div class="card error">{{ error }}</div>
                {% endif %}

                {% if report %}
                    <div class="card">
                        <h2>Your Decision Insights Report</h2>
                        <div class="report">{{ format_ai_report(report) }}</div>
                    </div>
                {% endif %}

                <p style="margin-top:30px;">
                    <a href="/app">Return Home</a> |
                    <a href="/dashboard">Decision Dashboard</a>
                </p>
            </div>

<script>
(function () {
    const sidebar = document.getElementById('proofpilotSidebar');
    const toggle = document.getElementById('sidebarToggle');
    const backdrop = document.getElementById('sidebarBackdrop');
    const themeButtons = document.querySelectorAll('[data-theme-toggle]');

    function applyTheme(theme) {
        if (theme !== 'dark' && theme !== 'light' && theme !== 'purple') theme = 'dark';
        document.documentElement.dataset.theme = theme;
        try { localStorage.setItem('proofpilot-theme', theme); } catch (e) {}
        themeButtons.forEach(function (button) {
            const label = theme === 'dark' ? 'Switch to light mode' : theme === 'light' ? 'Switch to purple mode' : 'Switch to dark mode';
            const text = button.querySelector('[data-theme-label]');
            if (text) text.textContent = label;
            button.setAttribute('aria-label', label);
        });
    }

    let savedTheme = 'dark';
    try { savedTheme = localStorage.getItem('proofpilot-theme') || 'dark'; } catch (e) {}
    applyTheme(savedTheme);

    themeButtons.forEach(function (button) {
        button.addEventListener('click', function () {
            applyTheme(({dark:'light',light:'purple',purple:'dark'})[document.documentElement.dataset.theme || 'dark']);
        });
    });

    function closeMenu() {
        if (sidebar) sidebar.classList.remove('open');
        if (backdrop) backdrop.classList.remove('open');
    }

    if (toggle && sidebar && backdrop) {
        toggle.addEventListener('click', function () {
            sidebar.classList.toggle('open');
            backdrop.classList.toggle('open');
        });
        backdrop.addEventListener('click', closeMenu);
        sidebar.querySelectorAll('a').forEach(function (link) {
            link.addEventListener('click', closeMenu);
        });
    }
})();
</script>

<script src="{{ url_for('static', filename='proofpilot-sidebar.js') }}"></script></body>
        </html>
    ''', report=report, error=error,
        live_patterns=live_patterns,
        live_opportunities=live_opportunities,
        live_risks=live_risks)






@app.route("/outcome-insights", methods=["GET", "POST"])
@login_required
def outcome_insights():
    import json

    report = ""
    error = ""
    outcome_count = 0

    if request.method == "POST":
        if not valid_auth_csrf():
            return "Invalid security token. Please refresh and try again.", 400

        if not os.environ.get("SERV_API_KEY"):
            error = "SERV API key is missing. Please set it in PowerShell."
        else:
            try:
                with sqlite3.connect(DATABASE) as conn:
                    outcomes = conn.execute("""
                        SELECT
                            dh.decision,
                            do.expected_outcome,
                            do.actual_outcome,
                            do.outcome_status,
                            do.lessons_learned,
                            do.created_at
                        FROM decision_outcomes do
                        JOIN decision_history dh
                            ON dh.id = do.decision_id
                        WHERE do.user_id = ?
                          AND dh.user_id = ?
                        ORDER BY do.updated_at DESC
                        LIMIT 30
                    """, (
                        session["user_id"],
                        session["user_id"]
                    )).fetchall()

                outcome_count = len(outcomes)

                if not outcomes:
                    error = (
                        "No saved decision outcomes are available yet. "
                        "Record some outcomes before requesting AI analysis."
                    )
                else:
                    history = [
                        {
                            "decision": row[0],
                            "expected_outcome": row[1],
                            "actual_outcome": row[2],
                            "outcome_status": row[3],
                            "lessons_learned": row[4],
                            "date": row[5]
                        }
                        for row in outcomes
                    ]

                    client = OpenAI(
                        base_url="https://inference-api.openserv.ai/v1",
                        api_key=os.environ.get("SERV_API_KEY")
                    )

                    response = client.chat.completions.create(
                        model="gpt-5.4-mini",
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are ProofPilot AI, an expert in decision "
                                    "evaluation and organisational learning. "
                                    "Analyse only the supplied decision outcome records. "
                                    "Compare expected outcomes with actual outcomes. "
                                    "Identify recurring patterns, strengths, weaknesses, "
                                    "risks, and lessons. Distinguish evidence from "
                                    "interpretation. Do not invent facts or claim "
                                    "statistical certainty from limited records. "
                                    "If the data is insufficient, state that clearly. "
                                    "Use clear headings and practical recommendations."
                                )
                            },
                            {
                                "role": "user",
                                "content": (
                                    "Analyse these saved ProofPilot decision outcomes. "
                                    "Provide: "
                                    "1. Overall outcome patterns. "
                                    "2. Common characteristics of successful decisions. "
                                    "3. Common causes or warning signs of unsuccessful "
                                    "or partially successful decisions. "
                                    "4. Differences between expected and actual outcomes. "
                                    "5. Recurring lessons and risks. "
                                    "6. Five practical recommendations for future "
                                    "decisions. "
                                    "7. Important limitations of this analysis.\n\n"
                                    + json.dumps(history, ensure_ascii=False)
                                )
                            }
                        ]
                    )

                    report = response.choices[0].message.content or ""

                    if not report:
                        error = "The AI returned an empty report. Please try again."

            except Exception as e:
                print("AI OUTCOME INSIGHTS ERROR:", repr(e))
                error = "Outcome analysis failed: " + str(e)

    return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>ProofPilot AI Outcome Insights</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='proofpilot-theme.css') }}">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
                * { box-sizing: border-box; }

                body {
                    margin: 0;
                    padding: 35px 20px;
                    min-height: 100vh;
                    background: #0B1220;
                    color: #F1F5F9;
                    font-family: Arial, sans-serif;
                    line-height: 1.25;
                }

                .container {
                    max-width: 950px;
                    margin: auto;
                }

                .card {
                    background: #142235;
                    border: 1px solid #263B50;
                    border-radius: 14px;
                    padding: 25px;
                    margin-bottom: 22px;
                }

                h1 { color: #2DD4BF; }

                h2 {
                    color: #2DD4BF;
                    font-size: 21px;
                }

                .muted { color: #94A3B8; }

                .button {
                    display: inline-block;
                    background: #2DD4BF;
                    color: #0B1220;
                    padding: 13px 22px;
                    border-radius: 8px;
                    border: none;
                    font-weight: bold;
                    cursor: pointer;
                    text-decoration: none;
                    font-size: 14px;
                }

                .error {
                    border-color: #B45353;
                    color: #FCA5A5;
                }

                .report {
                    white-space: pre-wrap;
                    overflow-wrap: anywhere;
                    color: #E2E8F0;
                    line-height: 1.25;
                }

                .report p {
                    margin: 2px 0 5px;
                    line-height: 1.25;
                }

                .report h1,
                .report h2,
                .report h3 {
                    margin: 8px 0 4px;
                    line-height: 1.2;
                }

                .report ul,
                .report ol {
                    margin: 2px 0 6px;
                    padding-left: 24px;
                }

                .report li {
                    margin-bottom: 2px;
                    line-height: 1.25;
                }

                .links a {
                    color: #2DD4BF;
                    text-decoration: none;
                    margin-right: 18px;
                }

                @media (max-width: 600px) {
                    body { padding: 20px 13px; }
                    .card { padding: 19px; }
                }

/* ProofPilot AI shared page branding */
.pp-brand {
    text-align: center;
    margin: 0 auto 25px;
    padding: 8px 0 4px;
}
.pp-brand-mark {
    width: 54px;
    height: 54px;
    margin: 0 auto 10px;
    border: 2px solid #2dd4bf;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #2dd4bf;
    font-size: 21px;
    font-weight: 800;
    box-shadow: 0 0 18px rgba(45,212,191,.22);
    animation: ppBrandPulse 3s ease-in-out infinite;
}
.pp-brand-name {
    margin: 0;
    color: #f1f5f9;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: .3px;
}
.pp-brand-name span {
    color: #2dd4bf;
}
.pp-brand-tagline {
    margin-top: 6px;
    color: #94a3b8;
    font-size: 12px;
    letter-spacing: .5px;
}
@keyframes ppBrandPulse {
    0%, 100% {
        box-shadow: 0 0 12px rgba(45,212,191,.16);
    }
    50% {
        box-shadow: 0 0 24px rgba(45,212,191,.38);
    }
}
@media (prefers-reduced-motion: reduce) {
    .pp-brand-mark {
        animation: none;
    }
}

</style>
        </head>
        <body>

<div class="pp-brand">
    <div class="pp-brand-mark">PP</div>
    <p class="pp-brand-name">ProofPilot <span>AI</span></p>
    <div class="pp-brand-tagline">Make Better Decisions. Build Better Outcomes.</div>
</div>

            <div class="container">
                <div class="card">
                    <h1>AI Outcome Insights</h1>
                    <p class="muted">
                        Learn from your past decisions. ProofPilot AI examines
                        recorded outcomes to identify patterns, lessons, risks,
                        and opportunities to improve future decisions.
                    </p>

                    <form method="POST">
                        <input type="hidden" name="csrf_token"
                               value="{{ csrf_token }}">
                        <button class="button" type="submit">
                            Analyse My Decision Outcomes
                        </button>
                    </form>
                </div>

                {% if error %}
                    <div class="card error">{{ error }}</div>
                {% endif %}

                {% if report %}
                    <div class="card">
                        <h2>Your AI Outcome Analysis</h2>
                        <p class="muted">
                            Analysis based on {{ outcome_count }} saved outcomes.
                        </p>
                        <div class="report">
                            {{ format_ai_report(report) }}
                        </div>
                    </div>
                {% endif %}

                <div class="card links">
                    <a href="/app">Return Home</a>
                    <a href="/dashboard">Decision Dashboard</a>
                    <a href="/insights">Decision Insights</a>
                </div>
            </div>
        </body>
        </html>
    """,
        report=report,
        error=error,
        outcome_count=outcome_count,
        csrf_token=session.get("auth_csrf_token", "")
    )





@app.route("/memory/favorite/<int:decision_id>", methods=["POST"])
@login_required
def toggle_memory_favorite(decision_id):
    if not valid_auth_csrf():
        return redirect(url_for("decision_memory"))

    try:
        with sqlite3.connect(DATABASE) as conn:
            record = conn.execute(
                "SELECT is_favorite FROM decision_history "
                "WHERE id = ? AND user_id = ?",
                (decision_id, session["user_id"])
            ).fetchone()

            if not record:
                return redirect(url_for("decision_memory"))

            new_status = 0 if record[0] else 1

            conn.execute(
                "UPDATE decision_history SET is_favorite = ? "
                "WHERE id = ? AND user_id = ?",
                (new_status, decision_id, session["user_id"])
            )
            conn.commit()

    except Exception as e:
        print("MEMORY FAVORITE ERROR:", repr(e))

    return redirect(url_for("decision_memory"))


@app.route("/memory/tags/<int:decision_id>", methods=["POST"])
@login_required
def update_memory_tags(decision_id):
    if not valid_auth_csrf():
        return redirect(url_for("decision_memory"))

    tags = request.form.get("tags", "").strip()
    tags = ", ".join(
        dict.fromkeys(
            tag.strip()[:40]
            for tag in tags.split(",")
            if tag.strip()
        )
    )

    if len(tags) > 200:
        return redirect(url_for("decision_memory"))

    try:
        with sqlite3.connect(DATABASE) as conn:
            conn.execute(
                "UPDATE decision_history SET tags = ? "
                "WHERE id = ? AND user_id = ?",
                (tags, decision_id, session["user_id"])
            )
            conn.commit()

    except Exception as e:
        print("MEMORY TAG UPDATE ERROR:", repr(e))

    return redirect(url_for("decision_memory"))

@app.route("/memory", methods=["GET", "POST"])
@login_required
def decision_memory():
    import re

    session.setdefault("auth_csrf_token", secrets.token_hex(32))

    query = ""
    matches = []
    report = ""
    error = ""
    selected_category = "All Decisions"
    selected_sort = "relevance"
    favorites_only = False

    memory_total = 0
    memory_favorites = 0
    memory_categories = {
        "Strategy": 0,
        "Risk Assessments": 0,
        "Compliance": 0,
        "Operations": 0,
        "Other": 0
    }
    memory_top_tags = []
    memory_tag_counts = {}
    memory_favorite_percentage = 0

    try:
        with sqlite3.connect(DATABASE) as conn:
            stats_records = conn.execute(
                "SELECT decision, analysis, category, is_favorite, tags "
                "FROM decision_history WHERE user_id = ?",
                (session["user_id"],)
            ).fetchall()

            timeline_records = conn.execute(
                "SELECT id, decision, created_at, category, is_favorite, analysis "
                "FROM (SELECT id, decision, created_at, category, is_favorite, analysis "
                "FROM decision_history WHERE user_id = ? "
                "ORDER BY id DESC LIMIT 20) "
                "ORDER BY id ASC",
                (session["user_id"],)
            ).fetchall()

        memory_timeline = []

        for item in timeline_records:
            category = item[3]

            if category == "Other":
                category = classify_decision_category(
                    item[1], item[5]
                )

            memory_timeline.append({
                "id": item[0],
                "decision": item[1],
                "date": item[2],
                "category": category,
                "is_favorite": item[4]
            })

        memory_total = len(stats_records)

        for record in stats_records:
            decision, analysis, category, favorite, tags = record

            if favorite:
                memory_favorites += 1

            if category == "Other":
                category = classify_decision_category(
                    decision, analysis
                )

            memory_categories[category] = (
                memory_categories.get(category, 0) + 1
            )

            for tag in tags.split(","):
                tag = tag.strip()
                if tag:
                    memory_tag_counts[tag] = (
                        memory_tag_counts.get(tag, 0) + 1
                    )

        memory_top_tags = sorted(
            memory_tag_counts.items(),
            key=lambda item: item[1],
            reverse=True
        )[:5]

        if memory_total:
            memory_favorite_percentage = round(
                memory_favorites / memory_total * 100
            )

    except Exception as e:
        print("MEMORY STATISTICS ERROR:", repr(e))

    if request.method == "POST":
        query = request.form.get("query", "").strip()[:300]
        favorites_only = request.form.get("favorites_only") == "1"
        selected_category = request.form.get(
            "category", "All Decisions"
        )
        selected_sort = request.form.get("sort", "relevance")

        allowed_sorts = {
            "relevance",
            "newest",
            "oldest",
            "quality"
        }

        if selected_sort not in allowed_sorts:
            selected_sort = "relevance"

        allowed_categories = {
            "All Decisions",
            "Strategy",
            "Risk Assessments",
            "Compliance",
            "Operations",
            "Other"
        }

        if selected_category not in allowed_categories:
            selected_category = "All Decisions"

        if not query:
            error = "Please enter a decision or topic to search."
        else:
            stop_words = {
                "the", "and", "for", "that", "this", "with",
                "from", "have", "will", "would", "should",
                "could", "about", "into", "your", "what",
                "when", "where", "which", "their", "there",
                "then", "them", "they", "been", "being",
                "was", "were", "are", "our", "you", "how"
            }

            query_words = {
                word.lower()
                for word in re.findall(r"[a-zA-Z0-9]+", query)
                if len(word) > 2 and word.lower() not in stop_words
            }

            if not query_words:
                error = "Please enter a more specific search phrase."
            else:
                try:
                    with sqlite3.connect(DATABASE) as conn:
                        records = conn.execute(
                            "SELECT id, decision, analysis, created_at, category, is_favorite, tags "
                            "FROM decision_history WHERE user_id = ? ORDER BY id DESC LIMIT 100",
                            (session["user_id"],)
                        ).fetchall()

                    # Remove duplicate and near-duplicate decisions.
                    # Records are newest first, so the newest copy is retained.
                    unique_records = []
                    seen_decisions = []

                    for record in records:
                        decision_text = record[1] or ""

                        decision_words = {
                            word.lower()
                            for word in re.findall(
                                r"[a-zA-Z0-9]+",
                                decision_text
                            )
                            if len(word) > 2 and word.lower() not in stop_words
                        }

                        decision_numbers = set(
                            re.findall(r"\d+", decision_text)
                        )

                        is_duplicate = False

                        for previous_words, previous_numbers in seen_decisions:
                            if decision_numbers != previous_numbers:
                                continue

                            union = decision_words | previous_words
                            if not union:
                                continue

                            similarity = (
                                len(decision_words & previous_words) / len(union)
                            )

                            if similarity >= 0.88:
                                is_duplicate = True
                                break

                        if not is_duplicate:
                            unique_records.append(record)
                            seen_decisions.append((
                                decision_words,
                                decision_numbers
                            ))

                    records = unique_records

                    # Context-aware relevance ranking.
                    context_groups = {
                        "business": {
                            "business", "startup", "company", "supermarket",
                            "poultry", "entrepreneur", "enterprise"
                        },
                        "finance": {
                            "invest", "investment", "money", "capital",
                            "budget", "profit", "income", "revenue", "cost"
                        },
                        "risk": {
                            "risk", "uncertainty", "loss", "failure",
                            "uncertain", "downside", "security"
                        },
                        "employment": {
                            "job", "salary", "career", "employment",
                            "resign", "work", "employee"
                        },
                        "marketing": {
                            "advertising", "marketing", "customers",
                            "campaign", "sales", "promotion"
                        },
                        "operations": {
                            "operations", "management", "staff",
                            "equipment", "supply", "production"
                        }
                    }

                    query_context = {
                        category
                        for category, words in context_groups.items()
                        if query_words.intersection(words)
                    }

                    ranked = []

                    for record in records:
                        decision_text = record[1] or ""
                        analysis_text = record[2] or ""

                        decision_words = {
                            word.lower()
                            for word in re.findall(
                                r"[a-zA-Z0-9]+",
                                decision_text
                            )
                            if len(word) > 2
                        }

                        analysis_words = {
                            word.lower()
                            for word in re.findall(
                                r"[a-zA-Z0-9]+",
                                analysis_text
                            )
                            if len(word) > 2
                        }

                        decision_overlap = query_words.intersection(
                            decision_words
                        )

                        analysis_overlap = query_words.intersection(
                            analysis_words
                        )

                        record_context = {
                            category
                            for category, words in context_groups.items()
                            if words.intersection(
                                decision_words | analysis_words
                            )
                        }

                        shared_context = query_context.intersection(
                            record_context
                        )

                        score = (
                            len(decision_overlap) * 3
                            + len(analysis_overlap) * 1
                            + len(shared_context) * 2
                        )

                        if score > 0:
                            ranked.append((score, record))

                    ranked.sort(key=lambda item: item[0], reverse=True)

                    # AI semantic reranking: compare meaning, not only keywords.
                    selected = ranked[:8]

                    try:
                        semantic_candidates = [
                            {
                                "id": record[0],
                                "decision": (record[1] or "")[:500]
                            }
                            for record in records
                        ]

                        if semantic_candidates:
                            semantic_client = OpenAI(
                                base_url="https://inference-api.openserv.ai/v1",
                                api_key=os.environ.get("SERV_API_KEY")
                            )

                            semantic_response = semantic_client.chat.completions.create(
                                model="gpt-5.4-mini",
                                messages=[
                                    {
                                        "role": "system",
                                        "content": (
                                            "You are an expert semantic decision retrieval engine. "
                                            "Compare the new decision with every saved decision "
                                            "using underlying goals, business activities, financial "
                                            "commitments, circumstances, risks, and intended outcomes. "
                                            "Recognise conceptual relationships even when the wording "
                                            "is completely different. For example, leaving employment "
                                            "to start an agricultural venture is strongly related to "
                                            "starting a poultry farming business because both involve "
                                            "entrepreneurship, investment, and business startup risk. "
                                            "Rank the closest available decisions first. Prefer genuine "
                                            "conceptual relevance over superficial keyword overlap. "
                                            "Do not rank unrelated advertising decisions highly merely "
                                            "because they contain the word business or investment. "
                                            "Return up to 8 IDs, ordered from most to least relevant. "
                                            "Only use IDs supplied in the candidate list. Never invent IDs. "
                                            "Return an empty list only when there are genuinely no "
                                            "reasonably related saved decisions. "
                                            "Return only valid JSON in this format: "
                                            '{"relevant_ids": [2, 5, 8]}.'
                                        )
                                    },
                                    {
                                        "role": "user",
                                        "content": (
                                            "NEW DECISION:\n"
                                            + query
                                            + "\n\nSAVED DECISION CANDIDATES:\n"
                                            + str(semantic_candidates)
                                        )
                                    }
                                ]
                            )

                            semantic_text = (
                                semantic_response.choices[0].message.content or ""
                            ).strip()


                            import json
                            semantic_result = json.loads(semantic_text)

                            if isinstance(semantic_result, dict):
                                relevant_ids = semantic_result.get(
                                    "relevant_ids",
                                    semantic_result.get("ids", [])
                                )
                            elif isinstance(semantic_result, list):
                                relevant_ids = semantic_result
                            else:
                                relevant_ids = []

                            if isinstance(relevant_ids, list):
                                record_by_id = {
                                    record[0]: record for record in records
                                }
                                score_by_id = {record[0]: score for score, record in ranked}
                                semantic_selected = []

                                for decision_id in relevant_ids[:8]:
                                    if isinstance(decision_id, int) and decision_id in record_by_id:
                                        semantic_selected.append(
                                            (score_by_id.get(decision_id, 0), record_by_id[decision_id])
                                        )

                                if semantic_selected:
                                    selected = semantic_selected

                    except Exception as semantic_error:
                        print(
                            "SEMANTIC RANKING FALLBACK:",
                            repr(semantic_error)
                        )

                    if selected_category != "All Decisions":
                        selected = [
                            item for item in selected
                            if (
                                item[1][4]
                                if item[1][4] != "Other"
                                else classify_decision_category(
                                    item[1][1], item[1][2]
                                )
                            ) == selected_category
                        ]

                    if favorites_only:
                        selected = [
                            item for item in selected
                            if item[1][5] == 1
                        ]
                    max_relevance_score = max((item[0] for item in selected), default=0)

                    matches = [
                        {
                            "id": item[1][0],
                            "decision": item[1][1],
                            "date": item[1][3],
                            "score": item[0],
                            "match_percentage": (
                                round(item[0] / max_relevance_score * 100)
                                if max_relevance_score > 0 else 0
                            ),
                            "category": (
                                item[1][4]
                                if item[1][4] != "Other"
                                else classify_decision_category(
                                    item[1][1], item[1][2]
                                )
                            ),
                            "is_favorite": item[1][5],
                            "tags": item[1][6],
                            "quality_score": (
                                int(score_match.group(1))
                                if (score_match := re.search(
                                    r"(?:DECISION QUALITY SCORE|Score):\s*(\d{1,3})\s*/\s*100",
                                    item[1][2],
                                    re.IGNORECASE
                                ))
                                else -1
                            )
                        }
                        for item in selected
                    ]

                    if selected_sort == "newest":
                        matches.sort(
                            key=lambda item: (item["date"] or "", item["id"]),
                            reverse=True
                        )
                    elif selected_sort == "oldest":
                        matches.sort(
                            key=lambda item: (item["date"] or "", item["id"])
                        )
                    elif selected_sort == "quality":
                        matches.sort(
                            key=lambda item: (
                                item["quality_score"] >= 0,
                                item["quality_score"]
                            ),
                            reverse=True
                        )

                    if not selected:
                        error = (
                            "No similar saved decisions were found. "
                            "Try different keywords."
                        )

                    elif not os.environ.get("SERV_API_KEY"):
                        error = "SERV API key is missing. Please set it in PowerShell."

                    else:
                        historical_data = []

                        for item in selected:
                            record = item[1]
                            historical_data.append({
                                "decision_id": record[0],
                                "decision": record[1],
                                "date": record[3],
                                "previous_analysis": record[2][:3500]
                            })

                        client = OpenAI(
                            base_url="https://inference-api.openserv.ai/v1",
                            api_key=os.environ.get("SERV_API_KEY")
                        )

                        response = client.chat.completions.create(
                            model="gpt-5.4-mini",
                            messages=[
                                {
                                    "role": "system",
                                    "content": (
                                        "You are ProofPilot AI Decision Memory. "
                                        "Analyse historical decisions supplied from "
                                        "the user's saved decision database. "
                                        "Identify genuine similarities, relevant "
                                        "historical lessons, recurring risks, and "
                                        "useful questions to consider before acting. "
                                        "Distinguish facts from interpretations. "
                                        "Do not assume past decisions succeeded "
                                        "unless their outcomes are explicitly recorded. "
                                        "Do not invent outcomes or missing information. "
                                        "Explain when the historical matches are weak "
                                        "or incomplete. Use clear headings."
                                    )
                                },
                                {
                                    "role": "user",
                                    "content": (
                                        "NEW DECISION OR TOPIC:\\n"
                                        + query
                                        + "\\n\\nRELEVANT SAVED HISTORICAL DECISIONS:\\n"
                                        + str(historical_data)
                                        + "\\n\\nProvide: "
                                        "1. Similarities with past decisions. "
                                        "2. Relevant historical lessons. "
                                        "3. Recurring risks to consider. "
                                        "4. Important differences. "
                                        "5. Questions to investigate before acting. "
                                        "6. Practical recommendations."
                                    )
                                }
                            ]
                        )

                        report = response.choices[0].message.content or ""

                        if not report:
                            error = "The AI returned an empty report. Please try again."

                except Exception as e:
                    print("DECISION MEMORY ERROR:", repr(e))
                    error = "Decision Memory failed: " + str(e)

    return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>ProofPilot AI Decision Memory</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='proofpilot-theme.css') }}">
            <meta name="viewport" content="width=device-width, initial-scale=1">
            <style>
* {
    box-sizing: border-box;
}

body {
    margin: 0;
    padding: 38px 24px;
    min-height: 100vh;
    background: #0b1220;
    color: #f1f5f9;
    font-family: Arial, sans-serif;
    line-height: 1.7;
}

.container {
    max-width: 1150px;
    margin: auto;
}

h1 {
    color: #f1f5f9;
    font-size: 34px;
    letter-spacing: -.8px;
    margin-bottom: 8px;
}

h2 {
    color: #2dd4bf;
    font-size: 21px;
}

.container > p {
    color: #94a3b8;
    margin-bottom: 28px;
}

.card {
    background: linear-gradient(145deg, #172b38, #142235);
    border: 1px solid #294052;
    padding: 28px;
    border-radius: 18px;
    margin-top: 24px;
    box-shadow: 0 12px 30px rgba(0,0,0,.2);
    transition: border-color .2s, transform .2s;
}

.card:hover {
    border-color: #2dd4bf;
}

.card h2 {
    margin-top: 0;
    color: #2dd4bf;
}

.card p {
    color: #a8bacb;
}

input {
    box-sizing: border-box;
    width: 100%;
    padding: 16px 18px;
    margin: 12px 0 18px;
    border-radius: 12px;
    border: 1px solid #294052;
    background: #0b1726;
    color: #f1f5f9;
    font-size: 16px;
    outline: none;
    transition: border-color .2s, box-shadow .2s;
}

input:focus {
    border-color: #2dd4bf;
    box-shadow: 0 0 0 3px rgba(45,212,191,.14);
}

input::placeholder {
    color: #64748b;
}

button {
    background: linear-gradient(135deg, #0f766e, #2dd4bf);
    color: #071923;
    border: none;
    padding: 14px 25px;
    border-radius: 10px;
    cursor: pointer;
    font-size: 15px;
    font-weight: 700;
    transition: transform .2s, box-shadow .2s;
}

button:hover {
    transform: translateY(-2px);
    box-shadow: 0 7px 22px rgba(45,212,191,.22);
}

button:focus-visible,
a:focus-visible,
input:focus-visible {
    outline: 2px solid #2dd4bf;
    outline-offset: 3px;
}

.report {
    overflow-wrap: anywhere;
    color: #e2e8f0;
    line-height: 1.6;
    font-size: 15px;
    background: #0b1726;
    border: 1px solid #294052;
    border-radius: 12px;
    padding: 22px;
}

.report p {
    margin: 0 0 12px;
    line-height: 1.6;
}

.report h2,
.report h3,
.report h4 {
    color: #2dd4bf;
    line-height: 1.35;
    margin: 20px 0 9px;
}

.report ul,
.report ol {
    margin: 7px 0 14px;
    padding-left: 25px;
}

.report li {
    margin-bottom: 5px;
    line-height: 1.5;
}

.report blockquote {
    margin: 12px 0;
    padding: 10px 14px;
    border-left: 3px solid #2dd4bf;
    background: #142235;
    border-radius: 6px;
}

.error {
    color: #fecaca;
    background: rgba(127,29,29,.18);
    border: 1px solid #7f1d1d;
    padding: 14px 18px;
    border-radius: 10px;
}

a {
    color: #2dd4bf;
    text-decoration: none;
}

a:hover {
    color: #99f6e4;
    text-decoration: underline;
}

@media (max-width: 650px) {
    body {
        padding: 24px 14px;
    }

    h1 {
        font-size: 26px;
    }

    .card {
        padding: 19px;
    }

    .report {
        padding: 15px;
        font-size: 14px;
    }
}

.memory-match-card { margin: 18px 0; padding: 22px; border: 1px solid #294f58; border-radius: 15px; background: linear-gradient(135deg, #142235, #10202f); }
.match-score-row { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 12px; }
.match-score-label { color: #94a3b8; font-size: 13px; font-weight: 600; }
.match-percentage { font-size: 27px; font-weight: 800; }
.match-percentage.high { color: #2dd4bf; }
.match-percentage.medium { color: #e5b76a; }
.match-percentage.low { color: #94a3b8; }
.match-meter { width: 100%; height: 10px; overflow: hidden; border-radius: 20px; background: #26384a; margin-bottom: 18px; }
.match-meter-fill { display: block; height: 100%; border-radius: 20px; transition: width .4s ease; }
.match-meter-fill.high { background: #2dd4bf; }
.match-meter-fill.medium { background: #e5b76a; }
.match-meter-fill.low { background: #64748b; }

/* Decision Memory Statistics */
.memory-stats-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 16px;
    margin: 28px 0 20px;
}

.memory-stat-card,
.memory-stat-panel {
    background: linear-gradient(145deg, #142235, #10202f);
    border: 1px solid #294f58;
    border-radius: 15px;
    padding: 22px;
}

.memory-stat-label {
    color: #94a3b8;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

.memory-stat-value {
    color: #2dd4bf;
    font-size: 34px;
    font-weight: 800;
    margin: 12px 0 6px;
}

.memory-stat-foot {
    color: #94a3b8;
    font-size: 12px;
}

.memory-stat-panels {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-bottom: 28px;
}

.memory-stat-panel h3 {
    color: #f1f5f9;
    margin: 0 0 20px;
}

.memory-category-row {
    margin: 16px 0;
}

.memory-category-heading {
    display: flex;
    justify-content: space-between;
    color: #cbd5e1;
    font-size: 13px;
    margin-bottom: 8px;
}

.memory-category-track {
    height: 8px;
    background: #26384a;
    border-radius: 20px;
    overflow: hidden;
}

.memory-category-track span {
    display: block;
    height: 100%;
    background: linear-gradient(90deg, #2dd4bf, #0f9f91);
    border-radius: 20px;
}

.memory-tag-cloud {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
}

.memory-stat-tag {
    background: #1b3445;
    border: 1px solid #32616a;
    border-radius: 20px;
    color: #a8bacb;
    padding: 9px 13px;
    font-size: 12px;
}

.memory-stat-tag b {
    color: #2dd4bf;
    margin-left: 5px;
}

@media (max-width: 800px) {
    .memory-stats-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .memory-stat-panels {
        grid-template-columns: 1fr;
    }
}

@media (max-width: 480px) {
    .memory-stats-grid {
        grid-template-columns: 1fr;
    }
}


/* Decision Timeline */
.memory-timeline-panel {
    background: linear-gradient(145deg, #142235, #10202f);
    border: 1px solid #294f58;
    border-radius: 15px;
    padding: 24px;
    margin: 24px 0 30px;
}
.memory-timeline-heading {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 14px;
    margin-bottom: 22px;
}
.memory-timeline-heading h2 { color: #f1f5f9; margin: 0 0 6px; }
.memory-timeline-heading p { color: #94a3b8; margin: 0; font-size: 13px; }
.memory-timeline-count {
    background: #1b3445;
    color: #2dd4bf;
    border: 1px solid #32616a;
    border-radius: 20px;
    padding: 8px 12px;
    font-size: 12px;
    white-space: nowrap;
}
.memory-timeline {
    position: relative;
    margin-left: 8px;
    padding-left: 28px;
    border-left: 2px solid #32616a;
}
.memory-timeline-item { position: relative; padding: 0 0 24px; }
.memory-timeline-item:last-child { padding-bottom: 0; }
.memory-timeline-marker {
    position: absolute;
    left: -36px;
    top: 4px;
    width: 14px;
    height: 14px;
    border-radius: 50%;
    background: #2dd4bf;
    border: 3px solid #142235;
    box-shadow: 0 0 0 2px #2dd4bf;
}
.memory-timeline-content {
    background: #10202f;
    border: 1px solid #294f58;
    border-radius: 12px;
    padding: 16px 18px;
}
.memory-timeline-date { color: #94a3b8; font-size: 12px; margin-bottom: 8px; }
.memory-timeline-content h3 {
    color: #f1f5f9;
    margin: 0 0 12px;
    font-size: 16px;
    line-height: 1.5;
}
.memory-timeline-meta { display: flex; flex-wrap: wrap; gap: 8px; }
.memory-timeline-category,
.memory-timeline-favorite {
    font-size: 11px;
    border-radius: 20px;
    padding: 6px 10px;
}
.memory-timeline-category {
    color: #2dd4bf;
    background: #15363a;
    border: 1px solid #32616a;
}
.memory-timeline-favorite {
    color: #e5b76a;
    background: #382f20;
    border: 1px solid #76603a;
}
@media (max-width: 600px) {
    .memory-timeline-heading {
        align-items: flex-start;
        flex-direction: column;
    }
    .memory-timeline-panel { padding: 16px; }
}

@media print {
    body {
        background: white;
        color: black;
    }

    .card, .report {
        background: white;
        color: black;
        border: 1px solid #ddd;
        box-shadow: none;
    }

    h1, h2 {
        color: black;
    }

    button {
        display: none;
    }
}

/* ProofPilot AI shared page branding */
.pp-brand {
    text-align: center;
    margin: 0 auto 25px;
    padding: 8px 0 4px;
}
.pp-brand-mark {
    width: 54px;
    height: 54px;
    margin: 0 auto 10px;
    border: 2px solid #2dd4bf;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #2dd4bf;
    font-size: 21px;
    font-weight: 800;
    box-shadow: 0 0 18px rgba(45,212,191,.22);
    animation: ppBrandPulse 3s ease-in-out infinite;
}
.pp-brand-name {
    margin: 0;
    color: #f1f5f9;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: .3px;
}
.pp-brand-name span {
    color: #2dd4bf;
}
.pp-brand-tagline {
    margin-top: 6px;
    color: #94a3b8;
    font-size: 12px;
    letter-spacing: .5px;
}
@keyframes ppBrandPulse {
    0%, 100% {
        box-shadow: 0 0 12px rgba(45,212,191,.16);
    }
    50% {
        box-shadow: 0 0 24px rgba(45,212,191,.38);
    }
}
@media (prefers-reduced-motion: reduce) {
    .pp-brand-mark {
        animation: none;
    }
}


/* Shared ProofPilot navigation */
body {
    padding-left: 285px !important;
}
.pp-brand {
    display: none !important;
}
.sidebar {
    position: fixed;
    top: 0;
    left: 0;
    bottom: 0;
    width: 260px;
    padding: 28px 18px;
    background: #101c2d;
    border-right: 1px solid #26394d;
    z-index: 1000;
    overflow-y: auto;
}
.sidebar-brand {
    color: #f1f5f9;
    font-size: 22px;
    font-weight: 800;
    margin: 0 0 30px 8px;
}
.sidebar-brand span { color: #2dd4bf; }
.sidebar-label {
    margin: 24px 10px 10px;
    color: #718096;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}
.sidebar a {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 11px;
    margin: 4px 0;
    border-radius: 10px;
    color: #a8b6c8;
    text-decoration: none;
    font-size: 13px;
    font-weight: 600;
    transition: background .18s ease, color .18s ease;
}
.sidebar a:hover,
.sidebar a.active {
    color: #5eead4;
    background: rgba(45, 212, 191, .12);
}
.nav-badge {
    width: 32px;
    height: 32px;
    flex: 0 0 32px;
    display: grid;
    place-items: center;
    border-radius: 9px;
    background: #1b2b40;
    border: 1px solid #2b4057;
    color: #a8c1d4;
}
.nav-badge svg {
    width: 17px;
    height: 17px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.7;
    stroke-linecap: round;
    stroke-linejoin: round;
}
.sidebar a.active .nav-badge {
    color: #5eead4;
    background: rgba(45, 212, 191, .13);
    border-color: rgba(45, 212, 191, .28);
}
.theme-toggle {
    width: 100%;
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 0 0 22px;
    padding: 11px 12px;
    border: 1px solid #2b4057;
    border-radius: 10px;
    background: #17263a;
    color: #dbe7f2;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
}
.theme-toggle svg {
    width: 17px;
    height: 17px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.8;
}
.sidebar-toggle {
    display: none;
    position: fixed;
    top: 14px;
    left: 14px;
    z-index: 1102;
    width: 44px;
    height: 44px;
    border: 1px solid #2b4057;
    border-radius: 12px;
    background: #101c2d;
    color: #e2e8f0;
    font-size: 22px;
    cursor: pointer;
}
.sidebar-backdrop { display: none; }
@media (max-width: 760px) {
    body {
        padding: 78px 14px 24px !important;
    }
    .sidebar {
        width: 270px;
        transform: translateX(-105%);
        transition: transform .24s ease;
        z-index: 1101;
    }
    .sidebar.open { transform: translateX(0); }
    .sidebar-toggle { display: block; }
    .sidebar-backdrop.show {
        display: block;
        position: fixed;
        inset: 0;
        z-index: 1100;
        background: rgba(2, 6, 23, .65);
    }
}

/* Shared ProofPilot light theme */
html[data-theme="light"] body {
    background: #f4f7fb !important;
    color: #172033 !important;
}
html[data-theme="light"] .sidebar {
    background: #ffffff !important;
    border-right-color: #e2e8f0 !important;
    box-shadow: 4px 0 22px rgba(15, 23, 42, .05);
}
html[data-theme="light"] .sidebar-brand,
html[data-theme="light"] h1,
html[data-theme="light"] .settings-card h2 {
    color: #172033 !important;
}
html[data-theme="light"] .sidebar a { color: #475569 !important; }
html[data-theme="light"] .sidebar a:hover,
html[data-theme="light"] .sidebar a.active {
    color: #0f766e !important;
    background: #e6f7f4 !important;
}
html[data-theme="light"] .nav-badge {
    background: #f1f5f9 !important;
    border-color: #dbe3ec !important;
    color: #475569 !important;
}
html[data-theme="light"] .theme-toggle {
    background: #f1f5f9 !important;
    color: #334155 !important;
    border-color: #dbe3ec !important;
}
html[data-theme="light"] .sidebar-toggle {
    background: #ffffff !important;
    color: #172033 !important;
    border-color: #dbe3ec !important;
}
html[data-theme="light"] .settings-card,
html[data-theme="light"] .profile-container,
html[data-theme="light"] .panel,
html[data-theme="light"] .card,
html[data-theme="light"] .memory-stat-card,
html[data-theme="light"] .memory-stat-panel,
html[data-theme="light"] .memory-timeline-panel,
html[data-theme="light"] .sorting-panel,
html[data-theme="light"] .live-insight-panel {
    background: #ffffff !important;
    color: #334155 !important;
    border-color: #e2e8f0 !important;
    box-shadow: 0 8px 24px rgba(15, 23, 42, .05) !important;
}
html[data-theme="light"] label,
html[data-theme="light"] p,
html[data-theme="light"] .field-label,
html[data-theme="light"] .field-value,
html[data-theme="light"] .sorting-description {
    color: #475569;
}
html[data-theme="light"] input,
html[data-theme="light"] select,
html[data-theme="light"] textarea {
    background: #ffffff !important;
    color: #172033 !important;
    border-color: #cbd5e1 !important;
}
html[data-theme="light"] a { color: #0f766e; }


/* =========================================
   PROOFPILOT CLEAN WHITE LIGHT MODE
   ========================================= */

html[data-theme="light"],
html[data-theme="light"] body {
    background: #ffffff !important;
    color: #171717 !important;
}

/* Main application surfaces */
html[data-theme="light"] main,
html[data-theme="light"] .main-content,
html[data-theme="light"] .container,
html[data-theme="light"] .content {
    background: #ffffff !important;
    color: #171717 !important;
}

/* Sidebar and navigation */
html[data-theme="light"] .sidebar {
    background: #ffffff !important;
    border-right-color: #e5e5e5 !important;
    box-shadow: none !important;
}

html[data-theme="light"] .sidebar a {
    color: #404040 !important;
}

html[data-theme="light"] .sidebar a:hover,
html[data-theme="light"] .sidebar a.active {
    background: #f5f5f5 !important;
    color: #171717 !important;
}

/* Headings */
html[data-theme="light"] h1,
html[data-theme="light"] h2,
html[data-theme="light"] h3,
html[data-theme="light"] h4,
html[data-theme="light"] h5,
html[data-theme="light"] h6,
html[data-theme="light"] strong {
    color: #171717 !important;
}

/* Normal text */
html[data-theme="light"] p,
html[data-theme="light"] li,
html[data-theme="light"] label,
html[data-theme="light"] .field-label,
html[data-theme="light"] .field-value,
html[data-theme="light"] .sorting-description {
    color: #444444 !important;
}

/* Cards, panels and content containers */
html[data-theme="light"] .card,
html[data-theme="light"] .panel,
html[data-theme="light"] .chart-card,
html[data-theme="light"] .settings-card,
html[data-theme="light"] .profile-container,
html[data-theme="light"] .memory-stat-card,
html[data-theme="light"] .memory-stat-panel,
html[data-theme="light"] .memory-timeline-panel,
html[data-theme="light"] .sorting-panel,
html[data-theme="light"] .live-insight-panel,
html[data-theme="light"] .decision-composer,
html[data-theme="light"] .score-summary {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04) !important;
}

/* Form controls */
html[data-theme="light"] input,
html[data-theme="light"] textarea,
html[data-theme="light"] select {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #d4d4d4 !important;
}

html[data-theme="light"] input::placeholder,
html[data-theme="light"] textarea::placeholder {
    color: #888888 !important;
}

/* Small controls */
html[data-theme="light"] .theme-toggle,
html[data-theme="light"] .sidebar-toggle,
html[data-theme="light"] .composer-icon-button,
html[data-theme="light"] .composer-preview {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
}

/* Analysis and code surfaces */
html[data-theme="light"] .analysis,
html[data-theme="light"] .analysis p,
html[data-theme="light"] .analysis li {
    color: #333333 !important;
}

html[data-theme="light"] .analysis code,
html[data-theme="light"] .analysis blockquote {
    background: #f5f5f5 !important;
    color: #222222 !important;
}

/* Mobile dashboard */
html[data-theme="light"] .dashboard-mobile-header {
    background: #ffffff !important;
    border-bottom-color: #e5e5e5 !important;
}

html[data-theme="light"] .dashboard-mobile-avatar-initial {
    background: #f5f5f5 !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
}

</style>
        </head>
        <body>
<button class="sidebar-toggle" id="sidebarToggle" type="button" aria-label="Open navigation">&#9776;</button>
<div class="sidebar-backdrop" id="sidebarBackdrop"></div>
<nav class="sidebar" id="proofpilotSidebar" aria-label="Main navigation">
<div class="sidebar-brand">ProofPilot <span>AI</span></div>
<button class="theme-toggle" type="button" data-theme-toggle aria-label="Switch to light mode">
<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42"/></svg>
<span data-theme-label>Switch to light mode</span></button>
<div class="sidebar-label">Workspace</div>
<a href="/overview" class="{{ 'active' if request.path == '/overview' else '' }}"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12 12 4l9 8"/><path d="M5.5 10.5V20h13v-9.5"/><path d="M9 20v-6h6v6"/></svg></span><span>Overview</span></a>
<a href="/dashboard"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="5" rx="2"/><rect x="13" y="10" width="8" height="11" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/></svg></span><span>Dashboard</span></a>
<a href="/app"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 3.5h7l5 5V20a1.5 1.5 0 0 1-1.5 1.5h-10A1.5 1.5 0 0 1 6 20V5a1.5 1.5 0 0 1 1-1.5Z"/><path d="M14 3.5V9h5M12 12v6m-3-3h6"/></svg></span><span>New Decision</span></a>
<a href="/compare"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 11a8.5 8.5 0 1 1 2.2 6.2"/><path d="M3 4.5v6h6"/><path d="M12 7v5l3.5 2"/></svg></span><span>Decision History</span></a>
<a href="/memory" class="active" aria-current="page"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="5" r="2.2"/><circle cx="5" cy="18" r="2.2"/><circle cx="19" cy="18" r="2.2"/><circle cx="12" cy="13" r="2.2"/><path d="M12 7.2v3.6M10.2 14.3l-3.4 2.4m7-2.4 3.4 2.4"/></svg></span><span>AI Decision Memory</span></a>
<a href="/insights"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 20.5h18"/><rect x="5" y="11" width="3.5" height="7" rx="1"/><rect x="10.3" y="6.5" width="3.5" height="11.5" rx="1"/><rect x="15.6" y="3" width="3.5" height="15" rx="1"/></svg></span><span>Insights</span></a>
<div class="sidebar-label">Account</div>
<a href="/profile"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="8" r="3.5"/><path d="M4.5 20a7.5 7.5 0 0 1 15 0"/></svg></span><span>Profile</span></a>
<a href="/settings"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 8.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7Z"/><path d="m19.2 13.7 1.1.9-1.5 2.6-1.4-.5a7.8 7.8 0 0 1-1.8 1l-.3 1.5h-3l-.3-1.5a7.8 7.8 0 0 1-1.8-1l-1.4.5-1.5-2.6 1.1-.9a7.5 7.5 0 0 1 0-2l-1.1-.9 1.5-2.6 1.4.5a7.8 7.8 0 0 1 1.8-1l.3-1.5h3l.3 1.5a7.8 7.8 0 0 1 1.8 1l1.4-.5 1.5 2.6-1.1.9a7.5 7.5 0 0 1 0 2Z"/></svg></span><span>Settings</span></a>
<a href="/logout"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 17l5-5-5-5M15 12H3"/><path d="M12 3h6a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-6"/></svg></span><span>Logout</span></a>
</nav>


<div class="pp-brand">
    <div class="pp-brand-mark">PP</div>
    <p class="pp-brand-name">ProofPilot <span>AI</span></p>
    <div class="pp-brand-tagline">Make Better Decisions. Build Better Outcomes.</div>
</div>

            <div class="container">
                <h1>AI Decision Memory</h1>
                <p>
                    Search your historical decisions and discover
                    relevant lessons before making a new choice.
                </p>

                <div class="memory-stats-grid">
                    <div class="memory-stat-card">
                        <div class="memory-stat-label">TOTAL SAVED DECISIONS</div>
                        <div class="memory-stat-value">{{ memory_total }}</div>
                        <div class="memory-stat-foot">Decisions in your library</div>
                    </div>

                    <div class="memory-stat-card">
                        <div class="memory-stat-label">FAVOURITE DECISIONS</div>
                        <div class="memory-stat-value">{{ memory_favorites }}</div>
                        <div class="memory-stat-foot">{{ memory_favorite_percentage }}% of your library</div>
                    </div>

                    <div class="memory-stat-card">
                        <div class="memory-stat-label">CATEGORIES IN USE</div>
                        <div class="memory-stat-value">{{ memory_categories.values()|select('gt', 0)|list|length }}</div>
                        <div class="memory-stat-foot">Across five decision categories</div>
                    </div>

                    <div class="memory-stat-card">
                        <div class="memory-stat-label">TOP TAGS TRACKED</div>
                        <div class="memory-stat-value">{{ memory_top_tags|length }}</div>
                        <div class="memory-stat-foot">Your most-used tags</div>
                    </div>
                </div>

                <div class="memory-stat-panels">
                    <div class="memory-stat-panel">
                        <h3>Category Distribution</h3>
                        {% for category, count in memory_categories.items() %}
                            {% set pct = (count / memory_total * 100)|round|int if memory_total else 0 %}
                            <div class="memory-category-row">
                                <div class="memory-category-heading">
                                    <span>{{ category }}</span>
                                    <span>{{ count }}</span>
                                </div>
                                <div class="memory-category-track">
                                    <span style="width: {{ pct }}%;"></span>
                                </div>
                            </div>
                        {% endfor %}
                    </div>

                    <div class="memory-stat-panel">
                        <h3>Most-Used Tags</h3>
                        {% if memory_top_tags %}
                            <div class="memory-tag-cloud">
                                {% for tag, count in memory_top_tags %}
                                    <span class="memory-stat-tag">{{ tag }} <b>{{ count }}</b></span>
                                {% endfor %}
                            </div>
                        {% else %}
                            <p>No tags added yet. Add tags to saved decisions to see them here.</p>
                        {% endif %}
                    </div>
                </div>

                <div class="memory-timeline-panel">
                    <div class="memory-timeline-heading">
                        <div>
                            <h2>Decision Timeline</h2>
                            <p>Your 20 most recent saved decisions, in chronological order.</p>
                        </div>
                        <span class="memory-timeline-count">{{ memory_timeline|length }} decisions</span>
                    </div>

                    {% if memory_timeline %}
                        <div class="memory-timeline">
                            {% for item in memory_timeline %}
                                <div class="memory-timeline-item">
                                    <div class="memory-timeline-marker"></div>
                                    <div class="memory-timeline-content">
                                        <div class="memory-timeline-date">{{ item.date }}</div>
                                        <h3>{{ item.decision[:110] }}{% if item.decision|length > 110 %}...{% endif %}</h3>
                                        <div class="memory-timeline-meta">
                                            <span class="memory-timeline-category">{{ item.category }}</span>
                                            {% if item.is_favorite %}
                                                <span class="memory-timeline-favorite">Favourite</span>
                                            {% endif %}
                                        </div>
                                    </div>
                                </div>
                            {% endfor %}
                        </div>
                    {% else %}
                        <p>No saved decisions yet. Your timeline will appear after you save your first decision.</p>
                    {% endif %}
                </div>

                <div class="card">
                    <h2>Search Decision History</h2>
                    <form method="POST">
                        <label for="query">
                            Enter a new decision or topic:
                        </label>
                        <label for="category">
                            Filter by category:
                        </label>
                        <select id="category" name="category">
                            <option value="All Decisions" {% if selected_category == "All Decisions" %}selected{% endif %}>All Decisions</option>
                            <option value="Strategy" {% if selected_category == "Strategy" %}selected{% endif %}>Strategy</option>
                            <option value="Risk Assessments" {% if selected_category == "Risk Assessments" %}selected{% endif %}>Risk Assessments</option>
                            <option value="Compliance" {% if selected_category == "Compliance" %}selected{% endif %}>Compliance</option>
                            <option value="Operations" {% if selected_category == "Operations" %}selected{% endif %}>Operations</option>
                            <option value="Other" {% if selected_category == "Other" %}selected{% endif %}>Other</option>
                        </select>

                        <label style="display:flex; align-items:center; gap:10px; margin:16px 0; cursor:pointer;">
                            <input type="checkbox" name="favorites_only" value="1" {% if favorites_only %}checked{% endif %}>
                            <span>Show Favourites Only</span>
                        </label>

                        <div class="sorting-panel">
                            <div class="sorting-heading">Smart Sorting</div>
                            <div class="sorting-description">
                                Choose how ProofPilot AI organises your historical decisions.
                            </div>

                            <div class="sorting-options">
                                <label class="sort-option">
                                    <input type="radio" name="sort" value="relevance"
                                        {% if selected_sort == "relevance" %}checked{% endif %}>
                                    <span>Most Relevant</span>
                                </label>

                                <label class="sort-option">
                                    <input type="radio" name="sort" value="newest"
                                        {% if selected_sort == "newest" %}checked{% endif %}>
                                    <span>Newest First</span>
                                </label>

                                <label class="sort-option">
                                    <input type="radio" name="sort" value="oldest"
                                        {% if selected_sort == "oldest" %}checked{% endif %}>
                                    <span>Oldest First</span>
                                </label>

                                <label class="sort-option">
                                    <input type="radio" name="sort" value="quality"
                                        {% if selected_sort == "quality" %}checked{% endif %}>
                                    <span>Highest Quality</span>
                                </label>
                            </div>
                        </div>

                        <input
                            type="text"
                            id="query"
                            name="query"
                            value="{{ query }}"
                            placeholder="Example: Should I expand my business?"
                            maxlength="300"
                            required
                        >
                        <button type="submit">Search Decision Memory</button>
                    </form>
                </div>

                {% if error %}
                    <div class="card error">{{ error }}</div>
                {% endif %}

                {% if matches %}
                    <div class="card">
                        <h2>Relevant Historical Decisions</h2>
                        {% for item in matches %}
                            <div class="memory-match-card">
    <div class="match-score-row">
        <span class="match-score-label">RELEVANCE MATCH</span>
        <span class="match-percentage {% if item.match_percentage >= 75 %}high{% elif item.match_percentage >= 40 %}medium{% else %}low{% endif %}">
            {{ item.match_percentage }}% Match
        </span>
    </div>

    <div class="match-meter">
        <div class="match-meter-fill {% if item.match_percentage >= 75 %}high{% elif item.match_percentage >= 40 %}medium{% else %}low{% endif %}"
             style="width: {{ item.match_percentage }}%;">
        </div>
    </div>

    <h3>Decision #{{ item.id }}</h3>
    <p>{{ item.decision }}</p>

    <small>Category: {{ item.category }}</small><br>
    <small>Saved: {{ item.date }}</small>

    {% if item.tags %}
        <br><small>Tags: {{ item.tags }}</small>
    {% endif %}

    <form method="POST" action="{{ url_for('toggle_memory_favorite', decision_id=item.id) }}" style="margin-top:15px;">
        <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
        <button type="submit">
            {% if item.is_favorite %}Remove from Favourites{% else %}Add to Favourites{% endif %}
        </button>
    </form>

    <form method="POST" action="{{ url_for('update_memory_tags', decision_id=item.id) }}" style="margin-top:15px;">
        <input type="hidden" name="csrf_token" value="{{ csrf_token }}">
        <label style="display:block; margin-bottom:8px;">Edit Tags (separate with commas)</label>
        <input type="text" name="tags" value="{{ item.tags }}" maxlength="200" placeholder="Urgent, Financial, Strategic" style="width:100%; box-sizing:border-box; padding:10px; margin-bottom:10px;">
        <button type="submit">Save Tags</button>
    </form>
</div>
                            <hr>
                        {% endfor %}
                    </div>
                {% endif %}

                {% if report %}
                    <div class="card">
                        <h2>Historical Lessons and AI Analysis</h2>
                        <div class="report">{{ format_ai_report(report) }}</div>
                    </div>
                {% endif %}

                <p style="margin-top:30px;">
                    <a href="/app">Return Home</a> |
                    <a href="/dashboard">Decision Dashboard</a> |
                    <a href="/insights">AI Decision Insights</a>
                </p>
            </div>

<script>
(function () {
    const sidebar = document.getElementById('proofpilotSidebar');
    const toggle = document.getElementById('sidebarToggle');
    const backdrop = document.getElementById('sidebarBackdrop');
    const themeButtons = document.querySelectorAll('[data-theme-toggle]');

    function applyTheme(theme) {
        if (theme !== 'dark' && theme !== 'light' && theme !== 'purple') theme = 'dark';
        document.documentElement.dataset.theme = theme;
        try { localStorage.setItem('proofpilot-theme', theme); } catch (e) {}
        themeButtons.forEach(function (button) {
            const label = theme === 'dark' ? 'Switch to light mode' : theme === 'light' ? 'Switch to purple mode' : 'Switch to dark mode';
            const text = button.querySelector('[data-theme-label]');
            if (text) text.textContent = label;
            button.setAttribute('aria-label', label);
        });
    }

    let savedTheme = 'dark';
    try { savedTheme = localStorage.getItem('proofpilot-theme') || 'dark'; } catch (e) {}
    applyTheme(savedTheme);

    themeButtons.forEach(function (button) {
        button.addEventListener('click', function () {
            applyTheme(({dark:'light',light:'purple',purple:'dark'})[document.documentElement.dataset.theme || 'dark']);
        });
    });

    function closeMenu() {
        if (sidebar) sidebar.classList.remove('open');
        if (backdrop) backdrop.classList.remove('open');
    }

    if (toggle && sidebar && backdrop) {
        toggle.addEventListener('click', function () {
            sidebar.classList.toggle('open');
            backdrop.classList.toggle('open');
        });
        backdrop.addEventListener('click', closeMenu);
        sidebar.querySelectorAll('a').forEach(function (link) {
            link.addEventListener('click', closeMenu);
        });
    }
})();
</script>

<script src="{{ url_for('static', filename='proofpilot-sidebar.js') }}"></script></body>
        </html>
    """, query=query, matches=matches, report=report, error=error, csrf_token=session["auth_csrf_token"], selected_category=selected_category, selected_sort=selected_sort, favorites_only=favorites_only, memory_total=memory_total, memory_favorites=memory_favorites, memory_categories=memory_categories, memory_top_tags=memory_top_tags, memory_favorite_percentage=memory_favorite_percentage, memory_timeline=memory_timeline)



@app.route("/app", methods=["GET", "POST"])
@login_required
def home():
    decision = ""
    analysis = ""
    error = ""
    decision_score = ""
    risk_level = ""
    confidence_rating = ""
    score_rationale = ""
    if request.method == "GET" and request.args.get("history_id"):
        try:
            saved = get_saved_report(int(request.args["history_id"]), session["user_id"])
            if saved:
                decision, analysis = saved
            else:
                error = "Saved report not found."
        except ValueError:
            error = "Invalid history entry."

    if request.method == "POST":
        decision = request.form.get("decision", "").strip()
        attachment_context = ""
        uploaded_images = []

        try:
            attachment_context = extract_uploaded_documents(
                request.files.getlist("attachments")
            )
            uploaded_images = extract_uploaded_images(
                request.files.getlist("images")
            )
        except ValueError as upload_error:
            error = str(upload_error)

        if error:
            pass
        elif not decision:
            error = "Please enter a decision to analyse."

        elif not os.environ.get("SERV_API_KEY"):
            error = "SERV API key is missing. Please set it in PowerShell."

        else:
            try:
                client = OpenAI(
                    base_url="https://inference-api.openserv.ai/v1",
                    api_key=os.environ.get("SERV_API_KEY")
                )

                response = client.chat.completions.create(
                    model="gpt-5.4-mini",
                    messages=[
                        {
                            "role": "system",
                            "content": """

You are ProofPilot AI, an evidence-conscious and auditable decision-support assistant.

Analyse the user's decision objectively. Never invent facts, figures, sources, or evidence.

Structure every report using these sections:

1. DECISION SUMMARY
Restate the decision clearly.

2. KNOWN FACTS
List only information explicitly supplied by the user. If none is provided, say so.

3. KEY ASSUMPTIONS
Identify assumptions that must be true for the decision to succeed.

4. POTENTIAL BENEFITS
Explain realistic positive outcomes.

5. RISKS AND UNCERTAINTIES
Identify possible negative outcomes and what remains uncertain.

6. MISSING INFORMATION
List the most important information needed before acting.

7. RECOMMENDATION
Give a practical recommendation: proceed, proceed cautiously, delay, or avoid. Explain why.

8. CONFIDENCE ASSESSMENT
Use High, Medium, or Low confidence. Explain the evidence limitations behind that assessment. Do not present confidence as a statistical probability.

9. AUDIT TRAIL
Explain the key considerations that led to the recommendation. Show how assumptions, benefits, risks, and missing information affected the conclusion.

Clearly distinguish user-provided facts from assumptions and general reasoning. Do not claim to have verified information that you have not checked. Avoid guaranteeing outcomes.

10. DECISION QUALITY SCORE

Assign a Decision Quality Score from 0 to 100.

Evaluate the decision using:
- Evidence quality and availability.
- Clarity of the decision.
- Realistic feasibility.
- Potential benefits compared with risks.
- Important missing information.

Explain briefly why the decision received its score.

Also assign a RISK LEVEL: Low, Medium, or High.

Use these general score interpretations:
- 80-100: Strong decision foundation.
- 60-79: Reasonable foundation, but improvements are needed.
- 40-59: Significant uncertainties or weaknesses.
- 0-39: Weak decision foundation; substantial reconsideration is needed.

Do not confuse decision quality with the probability of success. A high score does not guarantee a successful outcome.
For consistency, present the scoring information exactly in this format:

DECISION QUALITY SCORE: [number]/100
RISK LEVEL: [Low, Medium, or High]
CONFIDENCE RATING: [High, Medium, or Low]
SCORE RATIONALE: [brief explanation]

11. ACTION PLAN

Provide a practical action plan based on the decision analysis.

Include these five subsections:

A. THREE IMMEDIATE ACTIONS
List three specific, practical actions the user should take next.

B. INFORMATION TO GATHER
Identify the most important information the user should obtain before acting.

C. RISKS TO MONITOR
List the key risks and explain what warning signs to watch for.

D. RECONSIDERATION TRIGGERS
Explain what new information or circumstances should cause the user to reconsider the decision.

E. SUGGESTED REVIEW DATE
Recommend a reasonable timeframe for reviewing the decision again. Do not invent a calendar date when the necessary timing information is unavailable.

Keep the action plan realistic and relevant to the user's decision. Do not invent facts, deadlines, or commitments.
"""
                        },
                        {
                            "role": "user",
                            "content": (
                                [
                                    {
                                        "type": "text",
                                        "text": f"Analyse this decision:\n{decision}" + (
                                            f"\n\nSupporting document contents:\n{attachment_context}"
                                            if attachment_context else ""
                                        )
                                    }
                                ] + [
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": image["data_url"]}
                                    }
                                    for image in uploaded_images
                                ]
                                if uploaded_images
                                else f"Analyse this decision:\n{decision}" + (
                                    f"\n\nSupporting document contents:\n{attachment_context}"
                                    if attachment_context else ""
                                )
                            )
                        }
                    ]
                )

                analysis = response.choices[0].message.content

                import re

                score_match = re.search(r"(?:DECISION QUALITY SCORE|Score):\s*(\d{1,3})\s*/\s*100", analysis, re.IGNORECASE)
                risk_match = re.search(r"RISK LEVEL:\s*(Low|Medium|High)", analysis, re.IGNORECASE)
                confidence_match = re.search(r"CONFIDENCE RATING:\s*(Low|Medium|High)", analysis, re.IGNORECASE)
                rationale_match = re.search(r"SCORE RATIONALE:\s*(.+)", analysis, re.IGNORECASE)

                if score_match:
                    decision_score = score_match.group(1)

                if risk_match:
                    risk_level = risk_match.group(1)

                if confidence_match:
                    confidence_rating = confidence_match.group(1)

                if rationale_match:
                    score_rationale = rationale_match.group(1).strip()

                save_decision(decision, analysis, session["user_id"])





            except Exception as e:
                error = f"SERV connection error: {str(e)}"

    return render_template_string(
        """
        <!DOCTYPE html>
        <html>
        <head>
            <title>ProofPilot AI</title>
        <link rel="stylesheet" href="{{ url_for('static', filename='proofpilot-theme.css') }}">
            <style>
* {
    box-sizing: border-box;
}

body {
    margin: 0;
    min-height: 100vh;
    padding: 30px;
    background: #0b1220;
    color: #f1f5f9;
    font-family: Arial, sans-serif;
    line-height: 1.7;
}

.topbar {
    max-width: 1250px;
    margin: 0 auto 35px;
    padding: 17px 25px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    background: #142235;
    border: 1px solid #294052;
    border-radius: 16px;
    box-shadow: 0 12px 35px rgba(0,0,0,.2);
}

.brand-name {
    color: #2dd4bf;
    font-size: 25px;
    font-weight: 800;
    text-decoration: none;
}

.topbar-right {
    display: flex;
    align-items: center;
    gap: 22px;
}

.welcome-message {
    color: #cbd5e1;
    font-size: 14px;
    font-weight: 600;
}

.profile-menu {
    position: relative;
}

.profile-menu summary {
    display: flex;
    align-items: center;
    gap: 9px;
    cursor: pointer;
    list-style: none;
    color: #e2e8f0;
}

.profile-menu summary::-webkit-details-marker {
    display: none;
}

.profile-avatar {
    width: 40px;
    height: 40px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 50%;
    background: #2dd4bf;
    color: #0b1220;
    font-weight: 800;
    font-size: 17px;
    object-fit: cover;
    overflow: hidden;
}

.profile-username {
    font-size: 14px;
    font-weight: 600;
}

.profile-arrow {
    color: #94a3b8;
}

.profile-dropdown {
    position: absolute;
    top: 52px;
    right: 0;
    z-index: 1000;
    box-sizing: border-box;
    width: 250px;
    max-width: calc(100vw - 32px);
    padding: 20px;
    background: #142235;
    border: 1px solid #3b536b;
    border-radius: 14px;
    box-shadow: 0 14px 32px rgba(0,0,0,.38);
}

.dropdown-label {
    display: block;
    margin-bottom: 10px;
    color: #5eead4;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.2px;
    line-height: 1.5;
}

.dropdown-username {
    display: block;
    margin-top: 0;
    color: #ffffff;
    font-size: 17px;
    font-weight: 750;
    line-height: 1.5;
    overflow-wrap: anywhere;
}

.dropdown-divider {
    height: 1px;
    margin: 14px 0;
    background: #294052;
}

.profile-dropdown .profile-link,
.profile-dropdown .logout-link {
    display: block;
    margin-bottom: 14px;
    color: #2dd4bf;
    text-decoration: none;
    font-weight: 600;
}

.profile-dropdown .profile-link:hover {
    color: #99f6e4;
}

.profile-dropdown .logout-link {
    margin-bottom: 0;
    color: #fca5a5;
}

body > p,
body > form,
body > .report,
body > .error {
    max-width: 1050px;
    margin-left: auto;
    margin-right: auto;
}

body > p {
    color: #a8bacb;
}

body > p a {
    display: inline-block;
    margin: 5px 8px 5px 0;
    padding: 9px 15px;
    color: #2dd4bf;
    background: #142235;
    border: 1px solid #294052;
    border-radius: 9px;
    text-decoration: none;
    font-weight: 600;
}

body > p a:hover {
    background: #1c3545;
}

h1, h2 {
    color: #f1f5f9;
}

h3 {
    color: #2dd4bf;
}

body > form {
    margin-top: 35px;
    padding: 30px;
    background: #142235;
    border: 1px solid #294052;
    border-radius: 18px;
    text-align: left;
    box-shadow: 0 15px 40px rgba(0,0,0,.2);
}

textarea {
    display: block;
    width: 100%;
    max-width: 100%;
    min-height: 145px;
    padding: 17px;
    background: #0b1726;
    color: #f1f5f9;
    border: 1px solid #385266;
    border-radius: 12px;
    font: inherit;
    resize: vertical;
}

textarea:focus {
    outline: none;
    border-color: #2dd4bf;
    box-shadow: 0 0 0 3px rgba(45,212,191,.13);
}

textarea::placeholder {
    color: #8295a8;
}

.decision-composer {
    position: relative;
    padding: 24px;
    border: 1px solid #294b5a;
    border-radius: 20px;
    background: linear-gradient(145deg, #142638, #0d1b2b);
    box-shadow: 0 18px 45px rgba(0, 0, 0, .24);
}

.decision-composer textarea {
    min-height: 125px;
    padding: 16px;
    border: 0;
    background: transparent;
    box-shadow: none;
    resize: vertical;
}

.decision-composer textarea:focus {
    border: 0;
    box-shadow: none;
}

.composer-toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-top: 14px;
    padding-top: 14px;
    border-top: 1px solid rgba(148, 163, 184, .16);
}

.composer-tools {
    display: flex;
    align-items: center;
    gap: 10px;
}

.composer-icon-button {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 42px;
    height: 42px;
    padding: 0;
    border: 1px solid #385266;
    border-radius: 12px;
    background: #102235;
    color: #9fb4c5;
    cursor: pointer;
}

.composer-icon-button:hover {
    border-color: #2dd4bf;
    color: #2dd4bf;
}

.composer-send-button {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 9px;
    min-height: 44px;
    padding: 0 20px;
    border: 0;
    border-radius: 12px;
    background: #0d9488;
    color: #ffffff;
    font-weight: 600;
    cursor: pointer;
}

.composer-send-button:hover {
    background: #0f766e;
}

.composer-attachment-menu {
    position: absolute;
    bottom: 76px;
    left: 24px;
    z-index: 50;
    display: none;
    min-width: 245px;
    padding: 8px;
    border: 1px solid rgba(148, 163, 184, .18);
    border-radius: 17px;
    background: #17212d;
    box-shadow: 0 18px 45px rgba(0, 0, 0, .48);
    backdrop-filter: blur(18px);
}

.composer-attachment-menu.open {
    display: grid;
    gap: 5px;
}

.composer-attachment-menu button {
    width: 100%;
    padding: 11px 12px;
    border: 0;
    border-radius: 9px;
    background: transparent;
    color: #e2e8f0;
    text-align: left;
    cursor: pointer;
}

.composer-attachment-menu button:hover {
    background: rgba(45, 212, 191, .1);
}

.composer-previews {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
}

.composer-preview {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    max-width: 100%;
    padding: 7px 10px;
    border: 1px solid #385266;
    border-radius: 10px;
    background: #102235;
    color: #cbd5e1;
    font-size: 13px;
    overflow-wrap: anywhere;
}

.composer-preview button {
    padding: 0 3px;
    border: 0;
    background: transparent;
    color: #fca5a5;
    cursor: pointer;
}

@media (max-width: 650px) {
    .decision-composer {
        padding: 16px;
    }

    .composer-toolbar {
        gap: 8px;
    }

    .composer-send-button {
        padding: 0 14px;
    }

    .composer-attachment-menu {
        left: 16px;
    }
}

button {
    padding: 13px 25px;
    background: linear-gradient(135deg, #2dd4bf, #0f9f91);
    color: #06221f;
    border: none;
    border-radius: 10px;
    cursor: pointer;
    font-size: 15px;
    font-weight: 800;
    transition: .2s ease;
}

button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(45,212,191,.2);
}

.report {
    margin: 30px auto;
    padding: 28px;
    background: #142235;
    border: 1px solid #294052;
    text-align: left;
    border-radius: 16px;
    overflow-wrap: anywhere;
}

.score-summary {
    margin: 20px 0;
    padding: 20px;
    background: #0b1726;
    border-left: 5px solid #2dd4bf;
    border-radius: 10px;
}

.score-strong {
    border-left-color: #2dd4bf;
}

.score-moderate {
    border-left-color: #e5b76a;
}

.score-weak {
    border-left-color: #fb923c;
}

.score-critical {
    border-left-color: #f87171;
}

.score-summary h3 {
    margin-top: 0;
    color: #2dd4bf;
}

.score-summary p {
    margin: 8px 0;
}

.analysis {
    white-space: normal;
    line-height: 1.8;
    overflow-wrap: anywhere;
    color: #dbe5ef;
    font-size: 15px;
    letter-spacing: 0.1px;
}

.analysis p {
    margin: 0 0 18px;
    color: #dbe5ef;
    line-height: 1.8;
}

.analysis h2,
.analysis h3,
.analysis h4 {
    margin: 26px 0 12px;
    padding-bottom: 0;
    border-bottom: none;
    color: #2dd4bf;
    line-height: 1.45;
    font-weight: 700;
}

.analysis h2 {
    font-size: 21px;
}

.analysis h3 {
    font-size: 18px;
}

.analysis h4 {
    font-size: 16px;
}

.analysis strong {
    color: #f1f5f9;
    font-weight: 700;
}

.analysis ul,
.analysis ol {
    margin: 10px 0 20px;
    padding-left: 27px;
    line-height: 1.8;
}

.analysis li {
    margin-bottom: 10px;
    padding-left: 5px;
    color: #dbe5ef;
    line-height: 1.75;
}

.analysis li::marker {
    color: #2dd4bf;
    font-weight: 700;
}

.analysis blockquote {
    margin: 12px 0;
    padding: 10px 14px;
    background: #0b1726;
    border-left: 4px solid #2dd4bf;
    border-radius: 8px;
    color: #a8bacb;
}

.analysis code {
    padding: 3px 6px;
    background: #0b1726;
    border-radius: 5px;
    color: #2dd4bf;
}

.analysis hr {
    border: 0;
    border-top: 1px solid #294052;
    margin: 18px 0;
}

.error {
    color: #fca5a5;
    margin: 20px auto;
    padding: 15px;
    background: rgba(127,29,29,.2);
    border: 1px solid #7f1d1d;
    border-radius: 10px;
}

@media (max-width: 700px) {
    body {
        padding: 15px;
        overflow-x: hidden;
    }

    .topbar {
        align-items: flex-start;
        flex-direction: column;
        padding: 17px;
        gap: 12px;
    }

    .topbar-right {
        width: 100%;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
    }

    .welcome-message {
        font-size: 12px;
        overflow-wrap: anywhere;
    }

    .profile-username {
        display: inline-block;
    }

    body > form,
    .report {
        box-sizing: border-box;
        width: 100%;
        max-width: 100%;
        padding: 20px;
    }

    textarea {
        box-sizing: border-box;
        width: 100%;
        font-size: 16px !important;
    }

    button {
        min-height: 46px;
        font-size: 16px;
    }

    .analysis {
        font-size: 14px;
        overflow-wrap: anywhere;
    }

    .analysis h2 { font-size: 19px; }
    .analysis h3 { font-size: 17px; }

    .analysis ul,
    .analysis ol {
        padding-left: 22px;
    }
}

@media (max-width: 420px) {
    body { padding: 10px; }
    body > form, .report { padding: 15px; }
    .topbar { padding: 14px; }
    .score-summary { padding: 15px; }
}

@media print {
    body, html {
        background: #ffffff !important;
        color: #000000 !important;
        font-size: 12pt !important;
    }

    .topbar,
    body > p,
    button,
    textarea,
    form {
        display: none !important;
    }

    .report,
    .analysis,
    .score-summary {
        background: #ffffff !important;
        color: #000000 !important;
        border: 1px solid #cccccc !important;
        box-shadow: none !important;
    }

    .analysis * {
        color: #000000 !important;
    }
}

/* ProofPilot AI shared page branding */
.pp-brand {
    text-align: center;
    margin: 0 auto 25px;
    padding: 8px 0 4px;
}
.pp-brand-mark {
    width: 54px;
    height: 54px;
    margin: 0 auto 10px;
    border: 2px solid #2dd4bf;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #2dd4bf;
    font-size: 21px;
    font-weight: 800;
    box-shadow: 0 0 18px rgba(45,212,191,.22);
    animation: ppBrandPulse 3s ease-in-out infinite;
}
.pp-brand-name {
    margin: 0;
    color: #f1f5f9;
    font-size: 23px;
    font-weight: 800;
    letter-spacing: .3px;
}
.pp-brand-name span {
    color: #2dd4bf;
}
.pp-brand-tagline {
    margin-top: 6px;
    color: #94a3b8;
    font-size: 12px;
    letter-spacing: .5px;
}
@keyframes ppBrandPulse {
    0%, 100% {
        box-shadow: 0 0 12px rgba(45,212,191,.16);
    }
    50% {
        box-shadow: 0 0 24px rgba(45,212,191,.38);
    }
}
@media (prefers-reduced-motion: reduce) {
    .pp-brand-mark {
        animation: none;
    }
}


/* Shared ProofPilot navigation */
body { padding-left:285px !important; }
.sidebar {
    position:fixed; top:0; left:0; bottom:0; width:260px;
    padding:28px 18px; background:#101c2d;
    border-right:1px solid #26394d; z-index:1000; overflow-y:auto;
}
.sidebar-brand { color:#f1f5f9; font-size:22px; font-weight:800; margin:0 0 32px 8px; }
.sidebar-brand span { color:#2dd4bf; }

.theme-toggle {
    display: flex;
    align-items: center;
    gap: 11px;
    width: 100%;
    margin: -18px 0 24px;
    padding: 11px 13px;
    border: 1px solid #30445a;
    border-radius: 11px;
    background: #17283b;
    color: #cbd5e1;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: background .2s, border-color .2s;
}
.theme-toggle:hover {
    background: rgba(45,212,191,.12);
    border-color: #2dd4bf;
}
.theme-toggle svg {
    width: 19px;
    height: 19px;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.8;
    stroke-linecap: round;
    stroke-linejoin: round;
}

.sidebar-label { color:#718096; font-size:11px; font-weight:700; letter-spacing:1.2px; margin:24px 8px 10px; text-transform:uppercase; }
.sidebar a { display:flex; align-items:center; gap:12px; color:#cbd5e1; text-decoration:none; padding:9px 12px; margin:4px 0; border-radius:9px; font-size:14px; }
.sidebar a:hover, .sidebar a.active { background:rgba(45,212,191,.13); color:#2dd4bf; }
.nav-badge { width:32px; height:32px; flex:0 0 32px; display:inline-flex; align-items:center; justify-content:center; border:1px solid #34485d; border-radius:9px; background:#17263a; color:#9fb0c3; }
.nav-badge svg { width:18px; height:18px; display:block; fill:none; stroke:currentColor; stroke-width:1.7; stroke-linecap:round; stroke-linejoin:round; }
.sidebar a:hover .nav-badge, .sidebar a.active .nav-badge { background:rgba(45,212,191,.16); border-color:#2dd4bf; color:#2dd4bf; }
.sidebar a.sidebar-section-link { display:block; margin:24px 8px 10px; padding:0; color:#718096; background:transparent; font-size:11px; font-weight:700; letter-spacing:1.2px; text-transform:uppercase; }
.sidebar a.sidebar-section-link:hover { color:#2dd4bf; background:transparent; }
/* ChatGPT-style mobile navigation */
.sidebar-toggle {
    display: none;
    position: fixed;
    top: 12px;
    left: 12px;
    z-index: 1100;
    width: 44px;
    height: 44px;
    padding: 0;
    border: 1px solid #385266;
    border-radius: 12px;
    background: rgba(16, 28, 45, .96);
    color: #cbd5e1;
    font-size: 0;
    cursor: pointer;
    align-items: center;
    justify-content: center;
    box-shadow: 0 6px 20px rgba(0,0,0,.18);
}

.sidebar-toggle::before {
    content: "\\2630";
    font-size: 23px;
    line-height: 1;
}

.sidebar-toggle:hover {
    background: #17283b;
    color: #2dd4bf;
}

.sidebar-backdrop {
    display: none;
}

@media (max-width: 760px) {
    body {
        padding: 68px 12px 20px !important;
        padding-left: 12px !important;
        padding-right: 12px !important;
        width: 100% !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
    }

    .sidebar {
        position: fixed !important;
        top: 0 !important;
        left: 0 !important;
        bottom: 0 !important;
        width: min(82vw, 300px) !important;
        max-width: 300px !important;
        padding: 22px 16px !important;
        transform: translateX(-110%) !important;
        visibility: hidden;
        transition: transform .28s ease, visibility .28s ease;
        box-shadow: 18px 0 45px rgba(0,0,0,.28);
        overscroll-behavior: contain;
        z-index: 1000;
    }

    .sidebar.open {
        transform: translateX(0) !important;
        visibility: visible;
    }

    .sidebar-toggle {
        display: inline-flex !important;
        z-index: 1100 !important;
    }

    .sidebar-backdrop.open {
        display: block;
        position: fixed;
        inset: 0;
        z-index: 900;
        background: rgba(2, 6, 12, .58);
        backdrop-filter: blur(2px);
    }

    .sidebar-brand {
        margin-top: 4px;
    }
}

/* ProofPilot New Decision light theme */
html[data-theme="light"] body {
    background: #f4f7fb !important;
    color: #172033 !important;
}

html[data-theme="light"] h1,
html[data-theme="light"] h2,
html[data-theme="light"] h3,
html[data-theme="light"] .pp-brand-name {
    color: #172033 !important;
}

html[data-theme="light"] .sidebar {
    background: #ffffff !important;
    border-right-color: #e2e8f0 !important;
    box-shadow: 4px 0 22px rgba(15, 23, 42, .05);
}

html[data-theme="light"] .sidebar-brand {
    color: #172033 !important;
}

html[data-theme="light"] .sidebar a {
    color: #475569 !important;
}

html[data-theme="light"] .sidebar a:hover,
html[data-theme="light"] .sidebar a.active {
    color: #0f766e !important;
    background: #e6f7f4 !important;
}

html[data-theme="light"] .nav-badge {
    background: #f1f5f9 !important;
    border-color: #dbe3ec !important;
    color: #475569 !important;
}

html[data-theme="light"] .theme-toggle {
    background: #f1f5f9 !important;
    color: #334155 !important;
    border-color: #dbe3ec !important;
}

html[data-theme="light"] .decision-composer,
html[data-theme="light"] body > form {
    background: #ffffff !important;
    border-color: #e2e8f0 !important;
    box-shadow: 0 12px 32px rgba(15, 23, 42, .07) !important;
}

html[data-theme="light"] .decision-composer textarea,
html[data-theme="light"] textarea {
    color: #172033 !important;
}

html[data-theme="light"] textarea::placeholder {
    color: #94a3b8 !important;
}

html[data-theme="light"] .composer-toolbar {
    border-top-color: #e2e8f0 !important;
}

html[data-theme="light"] .composer-icon-button,
html[data-theme="light"] .composer-preview {
    background: #f8fafc !important;
    border-color: #dbe3ec !important;
    color: #475569 !important;
}

html[data-theme="light"] .composer-attachment-menu {
    background: #ffffff !important;
    border-color: #e2e8f0 !important;
    box-shadow: 0 18px 45px rgba(15, 23, 42, .16) !important;
}

html[data-theme="light"] .composer-attachment-menu button {
    color: #334155 !important;
}

html[data-theme="light"] .composer-attachment-menu button:hover {
    background: #e6f7f4 !important;
}

html[data-theme="light"] .analysis,
html[data-theme="light"] .analysis p,
html[data-theme="light"] .analysis li {
    color: #334155 !important;
}

html[data-theme="light"] .analysis strong {
    color: #172033 !important;
}

html[data-theme="light"] .analysis blockquote,
html[data-theme="light"] .analysis code {
    background: #f1f5f9 !important;
    color: #334155 !important;
}

html[data-theme="light"] .analysis hr {
    border-top-color: #e2e8f0 !important;
}

html[data-theme="light"] .score-summary {
    background: #ffffff !important;
    border-color: #e2e8f0 !important;
    color: #334155 !important;
}

html[data-theme="light"] .score-summary h3 {
    color: #0f766e !important;
}

/* DECISION REPORT: COMPLETE LIGHT MODE */
html[data-theme="light"] .report {
    background: #ffffff !important;
    background-color: #ffffff !important;
    color: #334155 !important;
    border-color: #e2e8f0 !important;
    box-shadow: 0 12px 32px rgba(15, 23, 42, .06) !important;
}

html[data-theme="light"] .report .analysis,
html[data-theme="light"] .report .analysis p,
html[data-theme="light"] .report .analysis li,
html[data-theme="light"] .report .analysis strong {
    color: #334155 !important;
}

html[data-theme="light"] .report .analysis h2,
html[data-theme="light"] .report .analysis h3,
html[data-theme="light"] .report .analysis h4 {
    color: #0f766e !important;
}

html[data-theme="light"] .report .analysis blockquote,
html[data-theme="light"] .report .analysis code {
    background: #f1f5f9 !important;
    color: #334155 !important;
    border-color: #cbd5e1 !important;
}

html[data-theme="light"] .report .analysis li::marker {
    color: #0f766e !important;
}

html[data-theme="light"] .report .analysis hr {
    border-top-color: #e2e8f0 !important;
}

html[data-theme="light"] .report .score-summary {
    background: #f8fafc !important;
    color: #334155 !important;
    border-color: #e2e8f0 !important;
}

html[data-theme="light"] .report .score-summary h3 {
    color: #0f766e !important;
}



/* New Decision: compact mobile layout */
@media (max-width: 650px) {
    body {
        padding-left: 12px !important;
        padding-right: 12px !important;
        padding-bottom: 18px !important;
        overflow-x: hidden;
    }

    .pp-brand {
        display: none !important;
    }

    .brand-name {
        display: none !important;
    }

    .topbar {
        margin: 0 0 14px !important;
        padding: 12px 14px !important;
        gap: 8px !important;
    }

    .topbar-right {
        gap: 8px !important;
    }

    .decision-composer,
    body > form,
    .report {
        width: 100% !important;
        max-width: 100% !important;
        margin-left: auto !important;
        margin-right: auto !important;
        padding: 14px !important;
        border-radius: 15px !important;
    }

    .decision-composer textarea,
    textarea {
        width: 100% !important;
        min-height: 105px !important;
        padding: 13px !important;
        font-size: 16px !important;
        line-height: 1.5 !important;
    }

    .composer-toolbar {
        display: flex !important;
        align-items: center !important;
        justify-content: space-between !important;
        flex-wrap: wrap !important;
        gap: 10px !important;
    }

    .composer-tools {
        display: flex !important;
        flex-wrap: wrap !important;
        gap: 8px !important;
    }

    .composer-icon-button {
        width: 40px !important;
        height: 40px !important;
        min-width: 40px !important;
        padding: 8px !important;
    }

    .composer-send-button {
        min-height: 42px !important;
        padding: 0 14px !important;
        font-size: 14px !important;
    }

    .composer-previews {
        display: flex !important;
        flex-wrap: wrap !important;
        gap: 7px !important;
    }

    .composer-preview {
        max-width: 100% !important;
        overflow-wrap: anywhere !important;
    }

    .analysis {
        font-size: 14px !important;
        line-height: 1.6 !important;
    }

    .analysis h2 {
        font-size: 19px !important;
    }

    .analysis h3 {
        font-size: 16px !important;
    }

    .score-summary {
        padding: 14px !important;
    }
}

@media (max-width: 380px) {
    body {
        padding-left: 10px !important;
        padding-right: 10px !important;
    }

    .composer-toolbar {
        align-items: stretch !important;
    }

    .composer-send-button {
        flex: 1 1 100% !important;
    }
}


/* =========================================
   PROOFPILOT CLEAN WHITE LIGHT MODE
   ========================================= */

html[data-theme="light"],
html[data-theme="light"] body {
    background: #ffffff !important;
    color: #171717 !important;
}

/* Main application surfaces */
html[data-theme="light"] main,
html[data-theme="light"] .main-content,
html[data-theme="light"] .container,
html[data-theme="light"] .content {
    background: #ffffff !important;
    color: #171717 !important;
}

/* Sidebar and navigation */
html[data-theme="light"] .sidebar {
    background: #ffffff !important;
    border-right-color: #e5e5e5 !important;
    box-shadow: none !important;
}

html[data-theme="light"] .sidebar a {
    color: #404040 !important;
}

html[data-theme="light"] .sidebar a:hover,
html[data-theme="light"] .sidebar a.active {
    background: #f5f5f5 !important;
    color: #171717 !important;
}

/* Headings */
html[data-theme="light"] h1,
html[data-theme="light"] h2,
html[data-theme="light"] h3,
html[data-theme="light"] h4,
html[data-theme="light"] h5,
html[data-theme="light"] h6,
html[data-theme="light"] strong {
    color: #171717 !important;
}

/* Normal text */
html[data-theme="light"] p,
html[data-theme="light"] li,
html[data-theme="light"] label,
html[data-theme="light"] .field-label,
html[data-theme="light"] .field-value,
html[data-theme="light"] .sorting-description {
    color: #444444 !important;
}

/* Cards, panels and content containers */
html[data-theme="light"] .card,
html[data-theme="light"] .panel,
html[data-theme="light"] .chart-card,
html[data-theme="light"] .settings-card,
html[data-theme="light"] .profile-container,
html[data-theme="light"] .memory-stat-card,
html[data-theme="light"] .memory-stat-panel,
html[data-theme="light"] .memory-timeline-panel,
html[data-theme="light"] .sorting-panel,
html[data-theme="light"] .live-insight-panel,
html[data-theme="light"] .decision-composer,
html[data-theme="light"] .score-summary {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04) !important;
}

/* Form controls */
html[data-theme="light"] input,
html[data-theme="light"] textarea,
html[data-theme="light"] select {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #d4d4d4 !important;
}

html[data-theme="light"] input::placeholder,
html[data-theme="light"] textarea::placeholder {
    color: #888888 !important;
}

/* Small controls */
html[data-theme="light"] .theme-toggle,
html[data-theme="light"] .sidebar-toggle,
html[data-theme="light"] .composer-icon-button,
html[data-theme="light"] .composer-preview {
    background: #ffffff !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
}

/* Analysis and code surfaces */
html[data-theme="light"] .analysis,
html[data-theme="light"] .analysis p,
html[data-theme="light"] .analysis li {
    color: #333333 !important;
}

html[data-theme="light"] .analysis code,
html[data-theme="light"] .analysis blockquote {
    background: #f5f5f5 !important;
    color: #222222 !important;
}

/* Mobile dashboard */
html[data-theme="light"] .dashboard-mobile-header {
    background: #ffffff !important;
    border-bottom-color: #e5e5e5 !important;
}

html[data-theme="light"] .dashboard-mobile-avatar-initial {
    background: #f5f5f5 !important;
    color: #171717 !important;
    border-color: #e5e5e5 !important;
}


@media (max-width: 650px) {
    .profile-menu {
        position: static !important;
    }

    .profile-dropdown {
        position: fixed !important;
        top: 105px !important;
        right: 12px !important;
        left: auto !important;
        width: min(250px, calc(100vw - 24px)) !important;
        max-width: calc(100vw - 24px) !important;
        box-sizing: border-box !important;
        padding: 20px !important;
        background: #142235 !important;
        color: #ffffff !important;
        border: 1px solid #3b536b !important;
        border-radius: 14px !important;
        box-shadow: 0 14px 32px rgba(0,0,0,.38) !important;
        z-index: 99999 !important;
    }

    .profile-dropdown .dropdown-label {
        color: #5eead4 !important;
    }

    .profile-dropdown .dropdown-username {
        color: #ffffff !important;
    }
}

/* ProofPilot app visual polish */
.decision-composer {
    border-radius: 22px;
    padding: 28px;
    box-shadow: 0 16px 38px rgba(0, 0, 0, .20);
    transition: border-color .2s ease, box-shadow .2s ease;
}
.decision-composer:focus-within {
    border-color: rgba(45, 212, 191, .65);
    box-shadow: 0 18px 42px rgba(0, 0, 0, .24), 0 0 0 3px rgba(45, 212, 191, .08);
}
.decision-composer textarea {
    line-height: 1.7;
}
.score-summary {
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, .12);
}
.score-summary h3 {
    letter-spacing: -.02em;
}
.analysis {
    line-height: 1.85;
}
html[data-theme="light"] .decision-composer:focus-within {
    box-shadow: 0 8px 24px rgba(0, 0, 0, .06), 0 0 0 3px rgba(45, 212, 191, .12);
}
html[data-theme="light"] .score-summary {
    box-shadow: 0 8px 24px rgba(0, 0, 0, .045) !important;
}



/* Modern New Decision sidebar */
.sidebar {
    width: 264px;
    padding: 30px 18px;
    background: linear-gradient(180deg, #111f32 0%, #0c1727 100%);
    border-right: 1px solid rgba(148, 163, 184, .12);
    box-shadow: 12px 0 36px rgba(0, 0, 0, .12);
}

.sidebar-brand {
    font-size: 23px;
    letter-spacing: -.8px;
    margin: 0 0 34px 10px;
}

.sidebar-label,
.sidebar a.sidebar-section-link {
    color: #8293a8;
    font-size: 10px;
    letter-spacing: 1.5px;
    margin-top: 27px;
    margin-bottom: 12px;
}

.sidebar a {
    position: relative;
    min-height: 44px;
    padding: 7px 11px;
    margin: 5px 0;
    border: 1px solid transparent;
    border-radius: 12px;
    color: #b9c7d8;
    font-weight: 500;
    transition: background .2s ease, border-color .2s ease, color .2s ease, transform .2s ease;
}

.sidebar a:hover {
    background: rgba(45, 212, 191, .08);
    border-color: rgba(45, 212, 191, .12);
    color: #5eead4;
    transform: translateX(2px);
}

.sidebar a.active {
    background: linear-gradient(90deg, rgba(45, 212, 191, .17), rgba(45, 212, 191, .06));
    border-color: rgba(45, 212, 191, .2);
    color: #5eead4;
    font-weight: 650;
}

.sidebar a.active::before {
    content: "";
    position: absolute;
    left: -19px;
    top: 9px;
    bottom: 9px;
    width: 3px;
    border-radius: 0 4px 4px 0;
    background: #2dd4bf;
}

.nav-badge {
    width: 34px;
    height: 34px;
    flex-basis: 34px;
    border-radius: 10px;
    background: rgba(148, 163, 184, .07);
    border-color: rgba(148, 163, 184, .16);
}

.sidebar a.active .nav-badge {
    background: rgba(45, 212, 191, .14);
    border-color: rgba(45, 212, 191, .3);
}

.theme-toggle {
    border-radius: 12px;
    padding: 12px 13px;
    background: rgba(148, 163, 184, .07);
    border-color: rgba(148, 163, 184, .16);
}

/* Matching clean light sidebar */
html[data-theme="light"] .sidebar {
    background: #ffffff !important;
    border-right: 1px solid #e8edf3 !important;
    box-shadow: 8px 0 28px rgba(15, 23, 42, .035) !important;
}

html[data-theme="light"] .sidebar-brand {
    color: #172033 !important;
}

html[data-theme="light"] .sidebar-label,
html[data-theme="light"] .sidebar a.sidebar-section-link {
    color: #94a3b8 !important;
}

html[data-theme="light"] .sidebar a {
    color: #475569 !important;
    border-color: transparent !important;
}

html[data-theme="light"] .sidebar a:hover {
    background: #f0fdfa !important;
    border-color: #ccfbf1 !important;
    color: #0f766e !important;
}

html[data-theme="light"] .sidebar a.active {
    background: #e8f8f5 !important;
    border-color: #c8eee6 !important;
    color: #0f766e !important;
}

html[data-theme="light"] .sidebar a.active::before {
    background: #0d9488 !important;
}

html[data-theme="light"] .nav-badge {
    background: #f8fafc !important;
    border-color: #e2e8f0 !important;
    color: #64748b !important;
}

html[data-theme="light"] .sidebar a.active .nav-badge {
    background: #d9f5ef !important;
    border-color: #b7e8dc !important;
    color: #0f766e !important;
}

html[data-theme="light"] .theme-toggle {
    background: #f8fafc !important;
    border-color: #e2e8f0 !important;
    color: #334155 !important;
}


/* NEW DECISION Ã¢â‚¬â€ MODERN COMPOSER AND ANALYSIS REDESIGN */
.topbar {
    background: linear-gradient(135deg, #11283b, #102033) !important;
    border: 1px solid rgba(91, 211, 225, .16) !important;
    border-radius: 18px !important;
    box-shadow: 0 12px 32px rgba(0, 0, 0, .16) !important;
    padding: 18px 22px !important;
}

.welcome-message {
    color: #a9c1d0 !important;
}

.profile-username {
    color: #e4f5fa !important;
    font-weight: 650 !important;
}

.decision-composer,
body > form {
    background: linear-gradient(145deg, #12283a, #0d1d2d) !important;
    border: 1px solid rgba(76, 204, 220, .2) !important;
    border-radius: 22px !important;
    box-shadow: 0 18px 48px rgba(0, 0, 0, .22) !important;
}

.decision-composer {
    padding: 30px !important;
}

.decision-composer textarea,
body > form textarea {
    background: rgba(5, 17, 29, .55) !important;
    border: 1px solid rgba(148, 180, 198, .2) !important;
    border-radius: 15px !important;
    color: #e7f4fa !important;
    padding: 18px !important;
    line-height: 1.75 !important;
    transition: border-color .2s ease, box-shadow .2s ease !important;
}

.decision-composer textarea:focus,
body > form textarea:focus {
    border-color: #36d5e5 !important;
    box-shadow: 0 0 0 4px rgba(54, 213, 229, .1) !important;
    outline: none !important;
}

.decision-composer textarea::placeholder,
body > form textarea::placeholder {
    color: #8198a9 !important;
}

.composer-toolbar {
    border-top: 1px solid rgba(148, 180, 198, .14) !important;
    padding-top: 16px !important;
    margin-top: 16px !important;
}

.composer-icon-button,
.composer-preview {
    border: 1px solid rgba(148, 180, 198, .2) !important;
    border-radius: 11px !important;
    background: rgba(148, 180, 198, .07) !important;
    color: #c4d9e5 !important;
}

.composer-icon-button:hover {
    background: rgba(54, 213, 229, .12) !important;
    border-color: rgba(54, 213, 229, .45) !important;
    color: #65e8f1 !important;
}

.composer-send-button {
    background: linear-gradient(135deg, #42e0e8, #16b9c9) !important;
    color: #06232d !important;
    border: 0 !important;
    border-radius: 12px !important;
    font-weight: 750 !important;
    box-shadow: 0 7px 20px rgba(22, 185, 201, .2) !important;
}

.composer-send-button:hover {
    box-shadow: 0 10px 26px rgba(22, 185, 201, .3) !important;
    transform: translateY(-2px) !important;
}

.report {
    background: linear-gradient(145deg, #12283a, #0e1d2d) !important;
    border: 1px solid rgba(76, 204, 220, .19) !important;
    border-radius: 21px !important;
    padding: 32px !important;
    box-shadow: 0 18px 48px rgba(0, 0, 0, .2) !important;
}

.score-summary {
    background: linear-gradient(120deg, rgba(25, 65, 79, .65), rgba(13, 34, 49, .85)) !important;
    border: 1px solid rgba(54, 213, 229, .17) !important;
    border-left: 4px solid #36d5e5 !important;
    border-radius: 16px !important;
    padding: 23px !important;
    box-shadow: 0 10px 28px rgba(0, 0, 0, .12) !important;
}

.score-strong { border-left-color: #35d6b0 !important; }
.score-moderate { border-left-color: #e8bd68 !important; }
.score-weak { border-left-color: #fb9a58 !important; }
.score-critical { border-left-color: #f47782 !important; }

.score-summary h3 {
    color: #63e3ec !important;
    font-size: 17px !important;
    letter-spacing: -.2px !important;
}

.analysis {
    color: #cbdce7 !important;
    font-size: 15px !important;
    line-height: 1.85 !important;
    letter-spacing: 0 !important;
}

.analysis h2,
.analysis h3,
.analysis h4 {
    color: #61dce8 !important;
    font-weight: 750 !important;
    letter-spacing: -.35px !important;
}

.analysis h2 {
    font-size: 23px !important;
    margin-top: 32px !important;
}

.analysis h3 {
    font-size: 19px !important;
    margin-top: 27px !important;
}

.analysis strong {
    color: #f0f8fc !important;
}

.analysis blockquote {
    background: rgba(54, 213, 229, .065) !important;
    border-left: 3px solid #36d5e5 !important;
    border-radius: 0 12px 12px 0 !important;
    padding: 15px 18px !important;
}

.analysis code {
    background: rgba(54, 213, 229, .1) !important;
    color: #75e6ed !important;
}

.analysis li::marker {
    color: #4bd9e5 !important;
}

.error {
    border-radius: 13px !important;
    padding: 17px 19px !important;
}

/* Coordinated light theme */
html[data-theme="light"] .topbar {
    background: linear-gradient(135deg, #ffffff, #f3f9fc) !important;
    border-color: #dce9ef !important;
    box-shadow: 0 10px 28px rgba(15, 40, 60, .06) !important;
}

html[data-theme="light"] .welcome-message {
    color: #647789 !important;
}

html[data-theme="light"] .profile-username {
    color: #172b3c !important;
}

html[data-theme="light"] .decision-composer,
html[data-theme="light"] body > form {
    background: linear-gradient(145deg, #ffffff, #f7fbfd) !important;
    border-color: #dce9ef !important;
    box-shadow: 0 14px 36px rgba(15, 40, 60, .07) !important;
}

html[data-theme="light"] .decision-composer textarea,
html[data-theme="light"] body > form textarea {
    background: #f8fbfd !important;
    border-color: #d8e5ec !important;
    color: #172b3c !important;
}

html[data-theme="light"] .decision-composer textarea::placeholder,
html[data-theme="light"] body > form textarea::placeholder {
    color: #8799a8 !important;
}

html[data-theme="light"] .composer-toolbar {
    border-top-color: #e3edf2 !important;
}

html[data-theme="light"] .composer-icon-button,
html[data-theme="light"] .composer-preview {
    background: #f3f8fa !important;
    border-color: #dce8ee !important;
    color: #42596a !important;
}

html[data-theme="light"] .report {
    background: #ffffff !important;
    border-color: #dce9ef !important;
    box-shadow: 0 14px 36px rgba(15, 40, 60, .065) !important;
}

html[data-theme="light"] .score-summary {
    background: linear-gradient(120deg, #f1fafb, #f8fbfd) !important;
    border-color: #dce9ef !important;
    color: #334b5d !important;
}

html[data-theme="light"] .score-summary h3,
html[data-theme="light"] .analysis h2,
html[data-theme="light"] .analysis h3,
html[data-theme="light"] .analysis h4 {
    color: #087f91 !important;
}

html[data-theme="light"] .analysis,
html[data-theme="light"] .analysis p,
html[data-theme="light"] .analysis li {
    color: #405568 !important;
}

html[data-theme="light"] .analysis strong {
    color: #172b3c !important;
}

html[data-theme="light"] .analysis blockquote {
    background: #eff9fa !important;
    color: #496174 !important;
}

html[data-theme="light"] .analysis code {
    background: #eaf6f8 !important;
    color: #087f91 !important;
}

/* Responsive finishing */
@media (max-width: 700px) {
    .decision-composer {
        padding: 18px !important;
        border-radius: 17px !important;
    }

    .report {
        padding: 20px !important;
        border-radius: 17px !important;
    }

    .analysis h2 {
        font-size: 20px !important;
    }

    .analysis h3 {
        font-size: 17px !important;
    }
}

@media (prefers-reduced-motion: reduce) {
    .decision-composer,
    .composer-icon-button,
    .composer-send-button {
        transition: none !important;
    }
}
/* Keep mobile drawer sizing and behaviour unchanged */
@media (max-width: 760px) {
    .sidebar {
        width: min(82vw, 300px) !important;
        padding: 22px 16px !important;
    }
}

</style>

<meta name="viewport" content="width=device-width, initial-scale=1">
</head>

        <body>

<button class="sidebar-toggle" id="sidebarToggle" aria-label="Open navigation" aria-expanded="false">?</button>
<div class="sidebar-backdrop" id="sidebarBackdrop"></div>
<nav class="sidebar" id="proofpilotSidebar" aria-label="Main navigation">
    <div class="sidebar-brand">ProofPilot <span>AI</span></div>
            <button type="button" class="theme-toggle" data-theme-toggle aria-label="Switch to light mode">
                <svg class="theme-icon" viewBox="0 0 24 24" aria-hidden="true">
                    <circle cx="12" cy="12" r="4"/>
                    <path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42"/>
                </svg>
                <span>Light mode</span>
            </button>
    <a href="/overview" class="{{ 'active' if request.path == '/overview' else '' }}"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12 12 4l9 8"/><path d="M5.5 10.5V20h13v-9.5"/><path d="M9 20v-6h6v6"/></svg></span><span>Overview</span></a>
<a href="/dashboard" class="sidebar-section-link">Main</a>
    <a href="/dashboard"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="5" rx="2"/><rect x="13" y="10" width="8" height="11" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/></svg></span>Dashboard</a>
    <a href="/app" class="active"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M7 3.5h7l5 5V20a1.5 1.5 0 0 1-1.5 1.5h-10A1.5 1.5 0 0 1 6 20V5a1.5 1.5 0 0 1 1-1.5Z"/><path d="M14 3.5V9h5M12 12v6m-3-3h6"/></svg></span>New Decision</a>
    <a href="/compare"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 11a8.5 8.5 0 1 1 2.2 6.2"/><path d="M3 4.5v6h6"/><path d="M12 7v5l3.5 2"/></svg></span>Decision History</a>
    <a href="/memory"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="5" r="2.2"/><circle cx="5" cy="18" r="2.2"/><circle cx="19" cy="18" r="2.2"/><circle cx="12" cy="13" r="2.2"/><path d="M12 7.2v3.6M10.2 14.3l-3.4 2.4m7-2.4 3.4 2.4"/></svg></span>AI Decision Memory</a>
    <a href="/insights"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 20.5h18"/><rect x="5" y="11" width="3.5" height="7" rx="1"/><rect x="10.3" y="6.5" width="3.5" height="11.5" rx="1"/><rect x="15.6" y="3" width="3.5" height="15" rx="1"/></svg></span>Insights</a>
    <div class="sidebar-label">Account</div>
    <a href="/profile"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="8" r="3.5"/><path d="M4.5 20a7.5 7.5 0 0 1 15 0"/></svg></span>Profile</a>
    <a href="/settings"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 8.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7Z"/><path d="m19.2 13.7 1.1.9-1.5 2.6-1.4-.5a7.8 7.8 0 0 1-1.8 1l-.3 1.5h-3l-.3-1.5a7.8 7.8 0 0 1-1.8-1l-1.4.5-1.5-2.6 1.1-.9a7.5 7.5 0 0 1 0-2l-1.1-.9 1.5-2.6 1.4.5a7.8 7.8 0 0 1 1.8-1l.3-1.5h3l.3 1.5a7.8 7.8 0 0 1 1.8 1l1.4-.5 1.5 2.6-1.1.9a7.5 7.5 0 0 1 0 2Z"/></svg></span>Settings</a>
    <a href="/logout"><span class="nav-badge"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10 17l5-5-5-5M15 12H3"/><path d="M12 3h6a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-6"/></svg></span>Log out</a>
</nav>


<div class="pp-brand">
    <div class="pp-brand-mark">PP</div>
    <p class="pp-brand-name">ProofPilot <span>AI</span></p>
    <div class="pp-brand-tagline">Make Better Decisions. Build Better Outcomes.</div>
</div>

            <header class="topbar">
                <a class="brand-name" href="/app">ProofPilot AI</a>
                <div class="topbar-right">
                    <details class="profile-menu">
                        <summary aria-label="Open profile menu">
                            {% if session.get("profile_photo") and profile_photo_exists(session.get("profile_photo"), session.get("user_id")) %}
                                <img
                                    class="profile-avatar"
                                    src="{{ url_for('profile_photo', filename=session['profile_photo']) }}"
                                    alt="Profile photo"
                                >
                            {% else %}
                                <span class="profile-avatar" style="background:{{ avatar_gradient(session.get('user_id')) }};color:white;"><svg viewBox="0 0 24 24" width="24" height="24" aria-hidden="true"><circle cx="12" cy="8" r="4" fill="white"/><path d="M4 21c0-4.4 3.6-8 8-8s8 3.6 8 8" fill="white"/></svg></span>
                            {% endif %}
                            <span class="profile-username">{{ session.get("username", "User") }}</span>
                            <span class="profile-arrow">&#9662;</span>
                        </summary>
                        <div class="profile-dropdown">
                            <div class="dropdown-label">SIGNED IN AS</div>
                            <div class="dropdown-username">{{ session.get("username", "User") }}</div>
                        </div>
                    </details>
                </div>
            </header>

            <p>Make informed decisions with clarity and confidence.</p>

            <form class="decision-composer" method="POST" enctype="multipart/form-data">
                <h3>What decision do you need help with?</h3>

                <textarea id="decisionInput" name="decision"
                    placeholder="Ask ProofPilot AI about a decision you are considering..."
                    required>{{ decision }}</textarea>

                <input type="file" id="documentInput" name="attachments"
                    accept=".pdf,.docx,.txt" multiple hidden>

                <input type="file" id="imageInput" name="images"
                    accept="image/*" multiple hidden>

                <div class="composer-previews" id="composerPreviews"></div>

                <div class="composer-attachment-menu" id="attachmentMenu">
                    <button type="button" id="uploadDocumentsButton">
                        <span aria-hidden="true">?</span>
                        Add photos and files
                    </button>
                </div>

                <div class="composer-toolbar">
                    <div class="composer-tools">
                        <button class="composer-icon-button" type="button"
                            id="attachmentButton" aria-label="Attach files"
                            title="Attach files">
                            <svg width="21" height="21" viewBox="0 0 24 24"
                                fill="none" stroke="currentColor" stroke-width="2"
                                stroke-linecap="round" stroke-linejoin="round"
                                aria-hidden="true">
                                <path d="M12 5v14M5 12h14"/>
                            </svg>
                        </button>

                        <button class="composer-icon-button" type="button"
                            id="microphoneButton" aria-label="Voice input"
                            title="Voice input">
                            <svg width="20" height="20" viewBox="0 0 24 24"
                                fill="none" stroke="currentColor" stroke-width="2"
                                stroke-linecap="round" stroke-linejoin="round"
                                aria-hidden="true">
                                <rect x="9" y="2" width="6" height="12" rx="3"/>
                                <path d="M5 10a7 7 0 0 0 14 0M12 17v5m-4 0h8"/>
                            </svg>
                        </button>
                    </div>

                    <button class="composer-send-button" type="submit">
                        Analyze
                        <svg width="17" height="17" viewBox="0 0 24 24"
                            fill="none" stroke="currentColor" stroke-width="2"
                            stroke-linecap="round" stroke-linejoin="round"
                            aria-hidden="true">
                            <path d="M5 12h14M13 6l6 6-6 6"/>
                        </svg>
                    </button>
                </div>

                <p id="voiceStatus" role="status" aria-live="polite"
                    style="display:none; margin:10px 0 0; color:#9fb4c5; font-size:13px;"></p>
            </form>

            <script>
            (() => {
                const menu = document.getElementById("attachmentMenu");
                const attachButton = document.getElementById("attachmentButton");
                const documentInput = document.getElementById("documentInput");
                const imageInput = document.getElementById("imageInput");
                const previews = document.getElementById("composerPreviews");
                const textarea = document.getElementById("decisionInput");
                const voiceButton = document.getElementById("microphoneButton");
                const voiceStatus = document.getElementById("voiceStatus");

                if (
    !menu ||
    !attachButton ||
    !documentInput ||
    !imageInput ||
    !previews ||
    !textarea ||
    !voiceButton ||
    !voiceStatus
) {
    console.error("ProofPilot composer: required elements were not found.");
    return;
}

                attachButton.addEventListener("click", () => {
                    menu.classList.toggle("open");
                });

                document.getElementById("uploadDocumentsButton").addEventListener("click", () => {
                    menu.classList.remove("open");
                    const combinedInput = document.createElement("input");
                    combinedInput.type = "file";
                    combinedInput.accept = ".pdf,.docx,.txt,image/jpeg,image/png,image/webp";
                    combinedInput.multiple = true;
                    combinedInput.addEventListener("change", () => {
                        const documents = new DataTransfer();
                        const images = new DataTransfer();

                        Array.from(combinedInput.files).forEach(file => {
                            if (file.type.startsWith("image/")) {
                                images.items.add(file);
                            } else {
                                documents.items.add(file);
                            }
                        });

                        documentInput.files = documents.files;
                        imageInput.files = images.files;
                        updatePreviews();
                    });
                    combinedInput.click();
                });

                document.addEventListener("click", (event) => {
                    if (!menu.contains(event.target) && !attachButton.contains(event.target)) {
                        menu.classList.remove("open");
                    }
                });

                function updatePreviews() {
                    previews.replaceChildren();

                    [
                        { input: documentInput, label: "Document" },
                        { input: imageInput, label: "Image" }
                    ].forEach(({ input, label }) => {
                        Array.from(input.files).forEach((file, index) => {
                            const chip = document.createElement("div");
                            chip.className = "composer-preview";

                            if (input === imageInput && file.type.startsWith("image/")) {
                                const thumbnail = document.createElement("img");
                                thumbnail.src = URL.createObjectURL(file);
                                thumbnail.alt = file.name;
                                thumbnail.style.width = "72px";
                                thumbnail.style.height = "72px";
                                thumbnail.style.objectFit = "cover";
                                thumbnail.style.borderRadius = "8px";
                                chip.appendChild(thumbnail);
                            }

                            const name = document.createElement("span");
                            name.textContent = file.name;
                            name.title = file.name;

                            const remove = document.createElement("button");
                            remove.type = "button";
                            remove.textContent = "\u00D7";
                            remove.setAttribute("aria-label", "Remove " + file.name);
                            remove.addEventListener("click", () => {
                                const transfer = new DataTransfer();
                                Array.from(input.files).forEach((item, itemIndex) => {
                                    if (itemIndex !== index) transfer.items.add(item);
                                });
                                input.files = transfer.files;
                                updatePreviews();
                            });

                            chip.append(name, remove);
                            previews.appendChild(chip);
                        });
                    });
                }

                documentInput.addEventListener("change", updatePreviews);
                imageInput.addEventListener("change", updatePreviews);

                const SpeechRecognition =
                    window.SpeechRecognition || window.webkitSpeechRecognition;

                if (!SpeechRecognition) {
                    voiceButton.addEventListener("click", () => {
                        voiceStatus.style.display = "block";
                        voiceStatus.textContent =
                            "Voice input is not supported by this browser. Try a supported browser.";
                    });
                } else {
                    const recognition = new SpeechRecognition();
                    recognition.lang = navigator.language || "en-US";
                    recognition.continuous = false;
                    recognition.interimResults = false;

                    voiceButton.addEventListener("click", () => {
                        voiceStatus.style.display = "block";
                        voiceStatus.textContent = "Listening?";
                        voiceButton.disabled = true;

                        try {
                            recognition.start();
                        } catch (error) {
                            voiceButton.disabled = false;
                            voiceStatus.textContent =
                                "Voice input could not start. Please try again.";
                        }
                    });

                    recognition.addEventListener("result", (event) => {
                        const transcript = event.results[0][0].transcript.trim();
                        if (transcript) {
                            const existing = textarea.value.trim();
                            textarea.value = existing
                                ? existing + " " + transcript
                                : transcript;
                            textarea.dispatchEvent(new Event("input", { bubbles: true }));
                        }
                        voiceStatus.textContent = "Transcription added. You can edit it before analysis.";
                    });

                    recognition.addEventListener("error", (event) => {
                        voiceStatus.textContent = event.error === "not-allowed"
                            ? "Microphone permission was denied. Allow microphone access in your browser."
                            : "Voice input could not be completed. Please try again.";
                    });

                    recognition.addEventListener("end", () => {
                        voiceButton.disabled = false;
                    });
                }
            })();
            </script>

            {% if error %}
                <p class="error">{{ error }}</p>
            {% endif %}


{% if analysis %}
                <div class="report">
                    <h2>ProofPilot Decision Report</h2>
                      {% if decision_score %}
                        <div class="score-summary" style="border-left: 10px solid {{ '#22c55e' if decision_score|int >= 80 else '#eab308' if decision_score|int >= 60 else '#f97316' if decision_score|int >= 40 else '#ef4444' }}; background: {{ 'rgba(34,197,94,0.15)' if decision_score|int >= 80 else 'rgba(234,179,8,0.15)' if decision_score|int >= 60 else 'rgba(249,115,22,0.15)' if decision_score|int >= 40 else 'rgba(239,68,68,0.15)' }};">
                            <h3>Decision Quality Score</h3>
                            <p>{{ decision_score }}/100</p>
                            <div style="width: 100%; height: 16px; background: #334155; border-radius: 20px; overflow: hidden; margin: 15px 0;">
                                <div style="width: {{ decision_score|int }}%; height: 100%; background: {{ '#22c55e' if decision_score|int >= 80 else '#eab308' if decision_score|int >= 60 else '#f97316' if decision_score|int >= 40 else '#ef4444' }}; border-radius: 20px;"></div>
                            </div>
                            <p><strong>Risk Level:</strong> {{ risk_level }}</p>
                            <p><strong>Confidence:</strong> {{ confidence_rating }}</p>
                            <p><strong>Score Rationale:</strong> {{ score_rationale }}</p>
                        </div>
                    {% endif %}









                    <h3>Your Decision</h3>
                    <p>{{ decision }}</p>

                    <h3>AI Analysis</h3>
                    <div class="analysis">{{ format_ai_report(analysis) }}</div>
<button type="button" onclick="window.print()">Download Report as PDF</button>
                </div>
            {% endif %}


<script>
(function () {
    const sidebar = document.getElementById('proofpilotSidebar');
    const toggle = document.getElementById('sidebarToggle');
    const backdrop = document.getElementById('sidebarBackdrop');

    const themeButtons = document.querySelectorAll('[data-theme-toggle]');

    function applyTheme(theme) {
        if (theme !== 'dark' && theme !== 'light' && theme !== 'purple') theme = 'dark';
        document.documentElement.dataset.theme = theme;
        localStorage.setItem('proofpilot-theme', theme);

        themeButtons.forEach(function (button) {
            const label = button.querySelector('span');
            const nextLabel = theme === 'dark' ? 'Light mode' : theme === 'light' ? 'Purple mode' : 'Dark mode';

            if (label) {
                label.textContent = nextLabel;
            }

            button.setAttribute(
                'aria-label',
                'Switch to ' + nextLabel.toLowerCase()
            );
        });
    }

    const savedTheme = localStorage.getItem('proofpilot-theme') || 'dark';
    applyTheme(savedTheme);

    themeButtons.forEach(function (button) {
        button.addEventListener('click', function () {
            const currentTheme = document.documentElement.dataset.theme || 'dark';
            applyTheme(({dark:'light',light:'purple',purple:'dark'})[currentTheme]);
        });
    });

    function closeMenu() {
        sidebar.classList.remove('open');
        backdrop.classList.remove('open');
        toggle.setAttribute('aria-expanded', 'false');
    }
    toggle.addEventListener('click', function () {
        const opening = !sidebar.classList.contains('open');
        sidebar.classList.toggle('open', opening);
        backdrop.classList.toggle('open', opening);
        toggle.setAttribute('aria-expanded', String(opening));
    });
    backdrop.addEventListener('click', closeMenu);
})();
</script>

<script src="{{ url_for('static', filename='proofpilot-sidebar.js') }}"></script></body>
        </html>
        """,
        decision=decision,
        analysis=analysis,
        error=error,
        history=get_history(session["user_id"]),
        decision_score=decision_score,
        risk_level=risk_level,
        confidence_rating=confidence_rating,
        score_rationale=score_rationale

)



@app.route("/")
def public_home():
    return render_template_string("""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ProofPilot AI | Make Better Decisions</title>
<meta name="description" content="ProofPilot AI helps you analyse decisions, assess risks and make more confident choices.">

<style>
:root {
    --bg: #0B1220;
    --panel: #142235;
    --teal: #2DD4BF;
    --gold: #E5B76A;
    --text: #F1F5F9;
    --muted: #94A3B8;
}
* { box-sizing: border-box; }
body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: Arial, sans-serif;
}
a { text-decoration: none; color: inherit; }
header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 22px 7%;
    border-bottom: 1px solid #26374a;
    position: sticky;
    top: 0;
    background: rgba(11,18,32,.96);
    z-index: 10;
}
.logo { font-size: 25px; font-weight: bold; }
.logo span { color: var(--teal); }
nav { display: flex; gap: 28px; align-items: center; }
nav a { color: var(--muted); font-size: 14px; }
nav a:hover { color: var(--teal); }
.button {
    display: inline-block;
    padding: 13px 23px;
    border-radius: 7px;
    background: var(--teal);
    color: #071722;
    font-weight: bold;
    transition: .2s;
}
.button:hover { transform: translateY(-3px); }
.button-outline {
    border: 1px solid var(--teal);
    color: var(--teal);
    padding: 12px 22px;
    border-radius: 7px;
}
.hero {
    padding: 85px 7%;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 55px;
    align-items: center;
    min-height: 620px;
}
.eyebrow {
    color: var(--teal);
    text-transform: uppercase;
    letter-spacing: 3px;
    font-size: 12px;
    font-weight: bold;
}
h1 {
    font-size: clamp(42px, 5vw, 65px);
    line-height: 1.08;
    margin: 22px 0;
}
h1 span { color: var(--teal); }
.hero-copy {
    color: var(--muted);
    font-size: 17px;
    line-height: 1.8;
    max-width: 520px;
}
.hero-buttons { display: flex; gap: 15px; margin-top: 32px; flex-wrap: wrap; }
.hero-photo {
    position: relative;
    min-height: 430px;
    border-radius: 18px;
    background:
      linear-gradient(135deg,rgba(11,18,32,.15),rgba(11,18,32,.75)),
      url("https://images.unsplash.com/photo-1486406146926-c627a92ad1ab?auto=format&fit=crop&w=1200&q=85") center/cover;
    box-shadow: 0 20px 65px rgba(0,0,0,.4);
}
.preview {
    position: absolute;
    bottom: 25px;
    left: -35px;
    width: 83%;
    padding: 23px;
    border: 1px solid #365064;
    background: rgba(20,34,53,.97);
    border-radius: 13px;
    box-shadow: 0 15px 40px rgba(0,0,0,.4);
    animation: float 4s ease-in-out infinite;
}
@keyframes float {
    0%,100% { transform: translateY(0); }
    50% { transform: translateY(-10px); }
}
.preview-title { display:flex; justify-content:space-between; gap:10px; }
.preview-title strong { font-size: 14px; }
.live { color: var(--teal); font-size: 11px; }
.score-row { display:flex; justify-content:space-between; margin-top:23px; }
.score { font-size:37px; color:var(--teal); font-weight:bold; }
.progress { height:9px; background:#334155; border-radius:10px; margin:12px 0; overflow:hidden; }
.progress span { display:block; width:84%; height:100%; background:var(--teal); border-radius:10px; }
.metrics { display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:15px; }
.metric { background:#1b3047; padding:12px; border-radius:8px; font-size:12px; color:var(--muted); }
.metric strong { display:block; color:var(--text); font-size:16px; margin-top:6px; }
section.content { padding:85px 7%; }
.section-heading { text-align:center; max-width:700px; margin:0 auto 45px; }
.section-heading h2 { font-size:36px; margin:12px 0; }
.section-heading p { color:var(--muted); line-height:1.7; }
.features { display:grid; grid-template-columns:repeat(4,1fr); gap:18px; }
.feature {
    background:var(--panel);
    border:1px solid #263c51;
    border-radius:12px;
    padding:27px 22px;
    transition:.25s;
}
.feature:hover { transform:translateY(-6px); border-color:var(--teal); }
.icon { font-size:30px; margin-bottom:18px; }

.feature-visual {
    height: 112px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 18px;
    overflow: hidden;
}
.feature-visual svg {
    width: 150px;
    height: 108px;
    overflow: visible;
}
.visual-line { stroke: #2DD4BF; stroke-width: 3; stroke-linecap: round; fill: none; }
.visual-muted { stroke: #547087; stroke-width: 2; fill: none; }
.visual-fill { fill: rgba(45,212,191,.14); stroke: #2DD4BF; stroke-width: 2; }
.visual-dot { fill: #2DD4BF; }
.analysis-pulse { animation: analysisPulse 2s ease-in-out infinite; transform-origin: center; }
.analysis-flow { animation: analysisFlow 2.4s ease-in-out infinite; }
.risk-pulse { animation: riskPulse 2s ease-in-out infinite; transform-origin: center; }
.risk-dot { animation: riskBlink 1.5s ease-in-out infinite; }
.insight-bar { animation: insightGrow 2s ease-in-out infinite alternate; transform-origin: bottom; }
.insight-line { stroke-dasharray: 100; stroke-dashoffset: 100; animation: insightDraw 2.5s ease-in-out infinite; }
.memory-card { animation: memoryFloat 3s ease-in-out infinite; }
.memory-card:nth-child(2) { animation-delay: .4s; }
.memory-card:nth-child(3) { animation-delay: .8s; }
@keyframes analysisPulse { 50% { transform: scale(1.12); opacity: .65; } }
@keyframes analysisFlow { 50% { opacity: .35; transform: translateX(5px); } }
@keyframes riskPulse { 50% { transform: scale(1.06); opacity: .65; } }
@keyframes riskBlink { 50% { opacity: .25; } }
@keyframes insightGrow { to { transform: scaleY(1.18); } }
@keyframes insightDraw { 0% { stroke-dashoffset: 100; } 70%,100% { stroke-dashoffset: 0; } }
@keyframes memoryFloat { 50% { transform: translateY(-5px); } }
@media (prefers-reduced-motion: reduce) {
    .feature-visual *, .feature-visual *::before {
        animation: none !important;
    }
}
.feature h3 { font-size:18px; }
.feature p { color:var(--muted); line-height:1.7; font-size:14px; }
.workflow {
    display:grid;
    grid-template-columns:1fr 1fr;
    gap:45px;
    align-items:center;
}
.workflow img {
    width:100%;
    height:350px;
    object-fit:cover;
    border-radius:15px;
}
.steps { display:grid; gap:20px; }
.step { display:flex; gap:17px; align-items:flex-start; }
.number {
    min-width:38px;
    height:38px;
    border-radius:50%;
    background:#1d3e4c;
    color:var(--teal);
    display:grid;
    place-items:center;
    font-weight:bold;
}
.step p { color:var(--muted); line-height:1.6; margin-top:7px; }
.cta {
    margin:40px 7% 80px;
    padding:65px 25px;
    text-align:center;
    border-radius:18px;
    background:linear-gradient(120deg,#142235,#16434b);
}
.cta h2 { font-size:35px; }
.cta p { color:#b8cbd5; line-height:1.7; margin-bottom:28px; }
footer {
    border-top:1px solid #26374a;
    padding:30px 7%;
    display:flex;
    justify-content:space-between;
    gap:20px;
    flex-wrap:wrap;
    color:var(--muted);
    font-size:13px;
}
footer a { color:var(--teal); }

.differentiators {
    background: linear-gradient(180deg, #0B1220, #101D2E);
    border-top: 1px solid #26374A;
    border-bottom: 1px solid #26374A;
}
.differentiator-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 20px;
}
.differentiator-card {
    background: #142235;
    border: 1px solid #294157;
    border-radius: 14px;
    padding: 28px 24px;
    transition: transform .25s, border-color .25s, box-shadow .25s;
}
.differentiator-card:hover {
    transform: translateY(-7px);
    border-color: #2DD4BF;
    box-shadow: 0 15px 35px rgba(45,212,191,.10);
}

.differentiator-visual {
    height: 115px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 20px;
    overflow: hidden;
}
.differentiator-visual svg {
    width: 155px;
    height: 112px;
    overflow: visible;
}
.diff-line {
    fill: none;
    stroke: #2DD4BF;
    stroke-width: 2.5;
    stroke-linecap: round;
    stroke-linejoin: round;
}
.diff-muted {
    fill: none;
    stroke: #547087;
    stroke-width: 2;
}
.diff-fill {
    fill: rgba(45,212,191,.13);
    stroke: #2DD4BF;
    stroke-width: 2;
}
.diff-dot { fill: #2DD4BF; }
.quality-ring {
    stroke-dasharray: 220;
    stroke-dashoffset: 55;
    animation: qualityRing 3s ease-in-out infinite;
}
.quality-number {
    animation: qualityNumber 2s ease-in-out infinite;
}
.history-record {
    animation: historyFloat 2.8s ease-in-out infinite;
}
.history-record:nth-child(2) { animation-delay: .35s; }
.history-record:nth-child(3) { animation-delay: .7s; }
.network-node {
    animation: networkPulse 2s ease-in-out infinite;
}
.network-node:nth-child(2) { animation-delay: .3s; }
.network-node:nth-child(3) { animation-delay: .6s; }
.network-node:nth-child(4) { animation-delay: .9s; }
.plan-step {
    animation: planStep 2.4s ease-in-out infinite;
}
.plan-step:nth-child(2) { animation-delay: .4s; }
.plan-step:nth-child(3) { animation-delay: .8s; }
.plan-path {
    stroke-dasharray: 100;
    stroke-dashoffset: 100;
    animation: planPath 3s linear infinite;
}
.calendar-check {
    animation: calendarCheck 2s ease-in-out infinite;
    transform-origin: center;
}
.calendar-progress {
    animation: calendarProgress 3s ease-in-out infinite;
}
@keyframes qualityRing {
    0%,100% { stroke-dashoffset: 55; }
    50% { stroke-dashoffset: 15; }
}
@keyframes qualityNumber {
    50% { opacity: .55; }
}
@keyframes historyFloat {
    50% { transform: translateY(-5px); }
}
@keyframes networkPulse {
    50% { opacity: .35; transform: scale(.85); }
}
@keyframes planStep {
    50% { opacity: .4; }
}
@keyframes planPath {
    0% { stroke-dashoffset: 100; }
    100% { stroke-dashoffset: 0; }
}
@keyframes calendarCheck {
    50% { transform: scale(1.15); }
}
@keyframes calendarProgress {
    0%,100% { stroke-dashoffset: 45; }
    50% { stroke-dashoffset: 5; }
}
@media (prefers-reduced-motion: reduce) {
    .differentiator-visual *,
    .differentiator-visual *::before {
        animation: none !important;
    }
}
.differentiator-icon {
    width: 52px;
    height: 52px;
    display: grid;
    place-items: center;
    background: rgba(45,212,191,.12);
    border: 1px solid rgba(45,212,191,.25);
    border-radius: 12px;
    font-size: 25px;
    margin-bottom: 20px;
}
.differentiator-card h3 {
    color: #F1F5F9;
    font-size: 18px;
    margin: 0 0 12px;
}
.differentiator-card p {
    color: #94A3B8;
    font-size: 14px;
    line-height: 1.8;
    margin: 0;
}
.differentiator-label {
    display: inline-block;
    margin-top: 18px;
    color: #2DD4BF;
    font-size: 11px;
    font-weight: bold;
    letter-spacing: 1px;
    text-transform: uppercase;
}
@media(max-width:900px) {
    .differentiator-grid { grid-template-columns: 1fr 1fr; }
}
@media(max-width:600px) {
    .differentiator-grid { grid-template-columns: 1fr; }
}

@media(max-width:900px) {
    .hero { grid-template-columns:1fr; padding-top:60px; }
    .hero-photo { min-height:390px; margin:15px 0 0 25px; }
    .features { grid-template-columns:1fr 1fr; }
    .workflow { grid-template-columns:1fr; }
}
@media(max-width:600px) {
    header { padding:18px 5%; }
    nav { gap:12px; }
    nav a:not(.button-outline) { display:none; }
    .hero { padding:55px 6%; }
    .hero-photo { min-height:340px; margin-left:15px; }
    .preview { left:-15px; width:95%; padding:16px; }
    .features { grid-template-columns:1fr; }
    section.content { padding:65px 6%; }
    .section-heading h2 { font-size:29px; }
    .cta { margin:25px 5% 55px; }
}
</style>
</head>

<body>
<header>
    <a href="/" class="logo">ProofPilot <span>AI</span></a>
    <nav>
        <a href="#features">Features</a>
        <a href="#how-it-works">How It Works</a>
        <a href="/login" class="button-outline">Login</a>
        <a href="/register" class="button">Get Started</a>
    </nav>
</header>

<main>
<section class="hero">
    <div>
        <div class="eyebrow">Intelligent Decision Support</div>
        <h1>Make decisions with <span>clarity and confidence.</span></h1>
        <p class="hero-copy">
            Turn complex choices into structured, actionable insights.
            ProofPilot AI helps you analyse decisions, evaluate risks
            and understand your next best steps.
        </p>
        <div class="hero-buttons">
            <a href="/register" class="button">Start Your Journey</a>
            <a href="/login" class="button-outline">Login to Your Account</a>
        </div>
    </div>

    <div class="hero-photo">
        <div class="preview">
            <div class="preview-title">
                <strong>AI Decision Analysis</strong>
                <span class="live">LIVE PREVIEW</span>
            </div>
            <div class="score-row">
                <div>
                    <small style="color:#94A3B8">Decision Quality Score</small>
                    <div class="score" id="score">84/100</div>
                </div>
                <div style="text-align:right">
                    <small style="color:#94A3B8">Risk Assessment</small>
                    <strong style="display:block;color:#2DD4BF;margin-top:10px">Moderate</strong>
                </div>
            </div>
            <div class="progress"><span id="scorebar"></span></div>
            <div class="metrics">
                <div class="metric">AI Confidence<strong>High</strong></div>
                <div class="metric">Key Considerations<strong>06 Identified</strong></div>
            </div>
            <p style="font-size:11px;color:#94A3B8;margin-bottom:0">
                Illustrative dashboard preview
            </p>
        </div>
    </div>
</section>

<section class="content" id="features">
    <div class="section-heading">
        <div class="eyebrow">What ProofPilot AI Does</div>
        <h2>Better thinking. Better decisions.</h2>
        <p>Bring structure, evidence and intelligent analysis to the decisions that matter.</p>
    </div>

    <div class="features">
        <div class="feature">
            <div class="feature-visual">
                <svg viewBox="0 0 150 108" role="img" aria-label="Animated decision analysis illustration">
                    <rect x="18" y="17" width="114" height="74" rx="10" class="visual-muted"/>
                    <path d="M32 37 H75 M32 53 H65 M32 69 H88" class="visual-muted"/>
                    <circle cx="104" cy="37" r="9" class="visual-fill analysis-pulse"/>
                    <path d="M99 37 L103 41 L110 32" class="visual-line"/>
                    <circle cx="104" cy="69" r="5" class="visual-dot analysis-flow"/>
                    <path d="M91 69 H99" class="visual-line analysis-flow"/>
                </svg>
            </div>
            <h3>AI Decision Analysis</h3>
            <p>Explore options, evaluate trade-offs and receive structured AI-powered analysis.</p>
        </div>
        <div class="feature">
            <div class="feature-visual">
                <svg viewBox="0 0 150 108" role="img" aria-label="Animated risk assessment illustration">
                    <circle cx="75" cy="53" r="42" class="visual-muted risk-pulse"/>
                    <path d="M75 15 L108 28 V52 C108 73 94 87 75 96 C56 87 42 73 42 52 V28 Z" class="visual-fill"/>
                    <path d="M75 34 V59" class="visual-line"/>
                    <circle cx="75" cy="70" r="3.5" class="visual-dot risk-dot"/>
                    <circle cx="116" cy="22" r="5" class="visual-dot risk-dot"/>
                </svg>
            </div>
            <h3>Risk Assessment</h3>
            <p>Identify potential risks, uncertainties and factors that could affect your outcome.</p>
        </div>
        <div class="feature">
            <div class="feature-visual">
                <svg viewBox="0 0 150 108" role="img" aria-label="Animated decision insights illustration">
                    <path d="M22 88 H130 M22 18 V88" class="visual-muted"/>
                    <rect x="36" y="58" width="16" height="30" rx="3" class="visual-fill insight-bar"/>
                    <rect x="67" y="42" width="16" height="46" rx="3" class="visual-fill insight-bar"/>
                    <rect x="98" y="27" width="16" height="61" rx="3" class="visual-fill insight-bar"/>
                    <path d="M34 48 L70 32 L100 20 L123 10" class="visual-line insight-line"/>
                    <circle cx="123" cy="10" r="4" class="visual-dot"/>
                </svg>
            </div>
            <h3>Decision Insights</h3>
            <p>Understand decision quality, patterns and opportunities for improvement.</p>
        </div>
        <div class="feature">
            <div class="feature-visual">
                <svg viewBox="0 0 150 108" role="img" aria-label="Animated decision memory illustration">
                    <g class="memory-card">
                        <rect x="28" y="20" width="88" height="62" rx="8" class="visual-muted"/>
                    </g>
                    <g class="memory-card">
                        <rect x="35" y="15" width="88" height="62" rx="8" fill="#142235" stroke="#547087" stroke-width="2"/>
                    </g>
                    <g class="memory-card">
                        <rect x="42" y="10" width="88" height="62" rx="8" class="visual-fill"/>
                        <path d="M55 27 H108 M55 39 H98 M55 51 H88" class="visual-line"/>
                    </g>
                    <circle cx="117" cy="82" r="6" class="visual-dot analysis-pulse"/>
                </svg>
            </div>
            <h3>Decision Memory</h3>
            <p>Organise previous decisions and use relevant experience to inform future choices.</p>
        </div>
    </div>
</section>


<section class="content differentiators" id="why-proofpilot">
    <div class="section-heading">
        <div class="eyebrow">The ProofPilot Difference</div>
        <h2>More Than AI Answers. A Complete Decision Intelligence Platform.</h2>
        <p>
            ProofPilot AI goes beyond generating answers. It helps you evaluate
            choices, understand risks, learn from previous decisions, create
            action plans and review outcomes, all in one intelligent platform.
        </p>
    </div>

    <div class="differentiator-grid">
        <div class="differentiator-card">
            <div class="differentiator-visual">
                <svg viewBox="0 0 155 112" role="img" aria-label="Animated decision quality score gauge">
                    <circle cx="77" cy="53" r="35" class="diff-muted" stroke-width="7"/>
                    <circle cx="77" cy="53" r="35" class="diff-line quality-ring" stroke-width="7" transform="rotate(-90 77 53)"/>
                    <text x="77" y="51" text-anchor="middle" fill="#F1F5F9" font-size="22" font-weight="bold" class="quality-number">84</text>
                    <text x="77" y="68" text-anchor="middle" fill="#94A3B8" font-size="10">/ 100</text>
                    <circle cx="119" cy="24" r="5" class="diff-dot"/>
                </svg>
            </div>
            <h3>Decision Quality Scoring</h3>
            <p>Go beyond opinions with a structured score out of 100, supported by risk levels, confidence ratings and clear reasoning.</p>
            <span class="differentiator-label">Measure decision quality</span>
        </div>

        <div class="differentiator-card">
            <div class="differentiator-visual">
                <svg viewBox="0 0 155 112" role="img" aria-label="Animated decision history records">
                    <g class="history-record">
                        <rect x="22" y="29" width="105" height="64" rx="7" class="diff-muted"/>
                        <path d="M35 47 H105 M35 60 H91 M35 73 H78" class="diff-muted"/>
                    </g>
                    <g class="history-record">
                        <rect x="29" y="22" width="105" height="64" rx="7" fill="#142235" stroke="#547087" stroke-width="2"/>
                        <path d="M42 40 H112 M42 53 H98" class="diff-muted"/>
                    </g>
                    <g class="history-record">
                        <rect x="36" y="15" width="105" height="64" rx="7" class="diff-fill"/>
                        <path d="M49 34 H119 M49 47 H105 M49 60 H90" class="diff-line"/>
                        <circle cx="126" cy="25" r="5" class="diff-dot"/>
                    </g>
                </svg>
            </div>
            <h3>Intelligent Decision Memory</h3>
            <p>Find relevant past decisions, organise your decision history and use previous experience to inform new choices.</p>
            <span class="differentiator-label">Learn from experience</span>
        </div>

        <div class="differentiator-card">
            <div class="differentiator-visual">
                <svg viewBox="0 0 155 112" role="img" aria-label="Animated connected decision insights network">
                    <path d="M77 52 L35 24 M77 52 L119 24 M77 52 L35 86 M77 52 L119 86" class="diff-muted"/>
                    <path d="M35 24 L119 24 L119 86 L35 86 Z" class="diff-muted"/>
                    <circle cx="77" cy="52" r="13" class="diff-fill network-node"/>
                    <circle cx="35" cy="24" r="8" class="diff-fill network-node"/>
                    <circle cx="119" cy="24" r="8" class="diff-fill network-node"/>
                    <circle cx="35" cy="86" r="8" class="diff-fill network-node"/>
                    <circle cx="119" cy="86" r="8" class="diff-fill network-node"/>
                    <circle cx="77" cy="52" r="4" class="diff-dot"/>
                </svg>
            </div>
            <h3>AI-Powered Decision Insights</h3>
            <p>Discover patterns across your decisions and gain a clearer understanding of decision quality and potential risks.</p>
            <span class="differentiator-label">Discover useful patterns</span>
        </div>

        <div class="differentiator-card">
            <div class="differentiator-visual">
                <svg viewBox="0 0 155 112" role="img" aria-label="Animated actionable decision planning pathway">
                    <path d="M29 55 H126" class="diff-muted"/>
                    <path d="M29 55 H126" class="diff-line plan-path"/>
                    <g class="plan-step">
                        <circle cx="29" cy="55" r="13" class="diff-fill"/>
                        <path d="M23 55 L28 60 L36 49" class="diff-line"/>
                    </g>
                    <g class="plan-step">
                        <circle cx="77" cy="55" r="13" class="diff-fill"/>
                        <path d="M71 55 L76 60 L84 49" class="diff-line"/>
                    </g>
                    <g class="plan-step">
                        <circle cx="126" cy="55" r="13" class="diff-fill"/>
                        <path d="M120 55 L125 60 L133 49" class="diff-line"/>
                    </g>
                    <text x="29" y="86" text-anchor="middle" fill="#94A3B8" font-size="9">Review</text>
                    <text x="77" y="86" text-anchor="middle" fill="#94A3B8" font-size="9">Plan</text>
                    <text x="126" y="86" text-anchor="middle" fill="#94A3B8" font-size="9">Act</text>
                </svg>
            </div>
            <h3>Actionable Decision Planning</h3>
            <p>Turn analysis into practical next steps, information to gather, risks to monitor and triggers for reconsideration.</p>
            <span class="differentiator-label">Move from insight to action</span>
        </div>

        <div class="differentiator-card">
            <div class="differentiator-visual">
                <svg viewBox="0 0 155 112" role="img" aria-label="Animated decision review calendar">
                    <rect x="34" y="17" width="87" height="77" rx="8" class="diff-fill"/>
                    <path d="M34 39 H121 M55 12 V25 M99 12 V25" class="diff-line"/>
                    <path d="M49 52 H59 M69 52 H79 M89 52 H99 M49 68 H59 M69 68 H79" class="diff-muted"/>
                    <circle cx="94" cy="68" r="11" class="diff-fill calendar-check"/>
                    <path d="M89 68 L93 72 L100 63" class="diff-line calendar-check"/>
                    <path d="M46 85 H108" class="diff-muted" stroke-width="4"/>
                    <path d="M46 85 H108" class="diff-line calendar-progress" stroke-width="4" stroke-dasharray="45" stroke-dashoffset="5"/>
                </svg>
            </div>
            <h3>Decision Review & Follow-Up</h3>
            <p>Track tasks, record progress and schedule decision reviews so important choices do not simply get forgotten.</p>
            <span class="differentiator-label">Stay accountable</span>
        </div>
    </div>
</section>

<section class="content" id="how-it-works">
    <div class="workflow">
        <div>
            <img src="https://images.unsplash.com/photo-1551434678-e076c223a692?auto=format&fit=crop&w=1100&q=85"
                 alt="Professionals collaborating around a workspace">
        </div>
        <div>
            <div class="eyebrow">A Clearer Decision Process</div>
            <h2 style="font-size:35px">From uncertainty to a practical plan.</h2>
            <div class="steps">
                <div class="step">
                    <div class="number">1</div>
                    <div><strong>Describe your decision</strong><p>Explain the situation or choice you are facing.</p></div>
                </div>
                <div class="step">
                    <div class="number">2</div>
                    <div><strong>Analyse the possibilities</strong><p>Review AI insights, risks, confidence and decision quality.</p></div>
                </div>
                <div class="step">
                    <div class="number">3</div>
                    <div><strong>Take informed action</strong><p>Use your report, action plan and follow-up tools.</p></div>
                </div>
            </div>
        </div>
    </div>
</section>

<div class="cta">
    <div class="eyebrow">Your Next Decision Starts Here</div>
    <h2>Think clearly. Choose confidently.</h2>
    <p>Create your ProofPilot AI account and bring more structure to your decisions.</p>
    <a href="/register" class="button">Create Your Free Account</a>

</div>
</main>

<footer>
    <div>Copyright 2026 ProofPilot AI. All rights reserved.</div>
    <div><a href="/login">Login</a> &nbsp; | &nbsp; <a href="/register">Create Account</a></div>
</footer>

<script>
const scores = [84, 88, 82, 91, 86];
let index = 0;
setInterval(() => {
    index = (index + 1) % scores.length;
    const score = scores[index];
    document.getElementById("score").textContent = score + "/100";
    document.getElementById("scorebar").style.width = score + "%";
}, 2500);
</script>
</body>
</html>
""")

if __name__ == "__main__":
    app.run(debug=True)
