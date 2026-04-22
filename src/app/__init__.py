from pathlib import Path

import matplotlib.pyplot as plt
from flask import Flask, send_from_directory

plt.style.use(Path(__file__).parent / "style.mplstyle")


def create_app() -> Flask:
    app = Flask(__name__)
    app.secret_key = "dev-secret-change-in-prod"

    from .routes.history import bp as history_bp
    from .routes.main import bp as main_bp
    from .routes.run import bp as run_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(run_bp)
    app.register_blueprint(history_bp)

    @app.route("/data/<path:filename>")
    def serve_data(filename):
        return send_from_directory(Path("data").resolve(), filename)

    return app
