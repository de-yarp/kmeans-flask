import threading
import webbrowser

from src.app.__init__ import create_app

app = create_app()


def open_browser():
    webbrowser.open("http://localhost:5001")


if __name__ == "__main__":
    threading.Timer(1.0, open_browser).start()
    app.run(host="0.0.0.0", port=5001, debug=True)
