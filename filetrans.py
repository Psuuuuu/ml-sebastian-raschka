import socket

from flask import Flask, send_file

app = Flask(__name__)

FILE_PATH = r"./pythonshare.mp4"  # Replace with the file you want to send


@app.route("/")
def download():
    return send_file(FILE_PATH, as_attachment=True)


def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    finally:
        s.close()
    return ip


if __name__ == "__main__":
    ip = get_local_ip()
    print("\nShare this link with your phone:\n")
    print(f"   http://{ip}:5000\n")
    print("Press CTRL+C to stop the server.")
    app.run(host="0.0.0.0", port=5000)
