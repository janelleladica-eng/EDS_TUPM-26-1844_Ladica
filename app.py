import os
import json
from flask import (
    Flask,
    render_template,
    redirect,
    url_for,
    flash,
    send_from_directory,
    abort,
)
from flask_login import (
    LoginManager,
    login_user,
    login_required,
    logout_user,
    current_user,
)
from flask_wtf.csrf import CSRFProtect
from sqlalchemy.exc import IntegrityError
from werkzeug.security import generate_password_hash, check_password_hash
from forms import RegisterForm, LoginForm
from models import db, User
from analysis.pipeline import run_full_pipeline, PipelineError

app = Flask(__name__, instance_relative_config=True)

# Load SECRET_KEY from environment variable (never hardcode production secrets in Git)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-placeholder-change-in-env")
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(app.instance_path, "app.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db.init_app(app)
csrf = CSRFProtect(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message = "Please sign in to access the protected REN-03 research workspace."
login_manager.login_message_category = "warning"

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
SUMMARY_JSON_PATH = os.path.join(BASE_DIR, "outputs", "tables", "ren03_analysis_summary.json")


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


def get_or_run_analysis(force_refresh: bool = False) -> dict | None:
    """Load cached REN-03 pipeline results or execute the pipeline if missing/requested."""
    if not force_refresh and os.path.exists(SUMMARY_JSON_PATH):
        try:
            with open(SUMMARY_JSON_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return run_full_pipeline(BASE_DIR)


# --- Public Routes ---

@app.route("/")
def home():
    return render_template("home.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    form = RegisterForm()
    if form.validate_on_submit():
        clean_email = form.email.data.strip().lower()
        existing_user = User.query.filter_by(email=clean_email).first()
        if existing_user:
            flash("An account with that email already exists. Please sign in.", "danger")
            return render_template("register.html", form=form)

        try:
            hashed_pw = generate_password_hash(form.password.data)
            user = User(email=clean_email, password=hashed_pw)
            db.session.add(user)
            db.session.commit()
        except IntegrityError:
            db.session.rollback()
            flash("An account with that email already exists. Please sign in.", "danger")
            return render_template("register.html", form=form)

        flash("Account created successfully! Please sign in to view the research dashboard.", "success")
        return redirect(url_for("login"))

    return render_template("register.html", form=form)


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    form = LoginForm()
    if form.validate_on_submit():
        clean_email = form.email.data.strip().lower()
        user = User.query.filter_by(email=clean_email).first()
        if user and check_password_hash(user.password, form.password.data):
            login_user(user)
            flash("Welcome back! Authenticated into REN-03 Solar Telemetry Workspace.", "success")
            return redirect(url_for("dashboard"))
        flash("Invalid email or password. Please verify your credentials.", "danger")

    return render_template("login.html", form=form)


@app.route("/logout", methods=["POST"])
@login_required
def logout():
    logout_user()
    return render_template("logout.html")


# --- Protected Research Routes ---

@app.route("/dashboard")
@login_required
def dashboard():
    analysis_data = None
    try:
        analysis_data = get_or_run_analysis(force_refresh=False)
    except PipelineError as err:
        flash(f"Data Pipeline Notice: {err}", "danger")
    except Exception as exc:
        flash(f"Unexpected processing error: {exc}", "danger")

    return render_template("dashboard.html", data=analysis_data)


@app.route("/run-analysis", methods=["POST"])
@login_required
def run_analysis():
    try:
        result = get_or_run_analysis(force_refresh=True)
        flash(
            f"Pipeline refreshed successfully in {result['runtime_ms']} ms "
            f"({result['cleaning_log']['final_clean_rows']} cleaned observations).",
            "success",
        )
    except PipelineError as err:
        flash(f"Pipeline Validation Error: {err}", "danger")
    except Exception as exc:
        flash(f"Unexpected Error During Refresh: {exc}", "danger")

    return redirect(url_for("dashboard"))


@app.route("/dataset")
@login_required
def dataset():
    analysis_data = None
    try:
        analysis_data = get_or_run_analysis(force_refresh=False)
    except PipelineError as err:
        flash(f"Data Pipeline Notice: {err}", "danger")

    return render_template("dataset.html", data=analysis_data)


@app.route("/methodology")
@login_required
def methodology():
    analysis_data = None
    try:
        analysis_data = get_or_run_analysis(force_refresh=False)
    except PipelineError:
        analysis_data = None

    return render_template("methodology.html", data=analysis_data)


# --- Protected Output Asset Routes ---

@app.route("/outputs/static/<path:filename>")
@login_required
def serve_static_output(filename):
    static_out_dir = os.path.join(BASE_DIR, "outputs", "static")
    if not os.path.exists(os.path.join(static_out_dir, filename)):
        abort(404)
    return send_from_directory(static_out_dir, filename)


@app.route("/outputs/animations/<path:filename>")
@login_required
def serve_animation_output(filename):
    anim_out_dir = os.path.join(BASE_DIR, "outputs", "animations")
    if not os.path.exists(os.path.join(anim_out_dir, filename)):
        abort(404)
    return send_from_directory(anim_out_dir, filename)


# --- Custom Error Handlers (Prevent Raw Tracebacks) ---

@app.errorhandler(404)
def not_found_error(error):
    flash("The requested page or research output was not found.", "warning")
    return redirect(url_for("home"))


@app.errorhandler(500)
def internal_error(error):
    db.session.rollback()
    flash("An internal application error occurred safely. Please try again.", "danger")
    return redirect(url_for("home"))


if __name__ == "__main__":
    os.makedirs(app.instance_path, exist_ok=True)
    with app.app_context():
        db.create_all()
    app.run(debug=True)