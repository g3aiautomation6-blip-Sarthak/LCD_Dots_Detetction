"""Single entry point of the display board tester (also the packaged program's main file).

    DisplayTester                         start the web app and open it in the browser
    DisplayTester --no-browser            web app only (e.g. a headless Raspberry Pi)
    DisplayTester inspect <photos> ...    command-line inspection (same options as inspect_board.py)
    DisplayTester camera [n | --list]     camera setup with live preview (camera_settings.py)
    DisplayTester --help

From source the same works as:  python tester.py ...
"""

import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else ""
    if cmd in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    if cmd == "inspect":
        import inspect_board
        return inspect_board.main(argv[1:])
    if cmd == "camera":
        import camera_settings
        return camera_settings.main(argv[1:])
    if cmd == "web":
        argv = argv[1:]
    from webapp import app
    return app.main(argv)


if __name__ == "__main__":
    sys.exit(main())
