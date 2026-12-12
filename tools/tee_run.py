"""Run a command, showing its output and keeping it in a file as well: build.bat's build step, which reads the
file for a failure on a file another program held open (known-issues.md, BUILD-LOCK).

    python tools/tee_run.py LOG COMMAND [ARG...]

The command's stdout and stderr go to the console and to LOG together, line by line as they come, the bytes
unchanged. Exits with the command's exit code.
"""
import subprocess
import sys


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    log, cmd = sys.argv[1], sys.argv[2:]
    out = sys.stdout.buffer
    with open(log, "wb") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in iter(p.stdout.readline, b""):
            out.write(line)
            out.flush()
            f.write(line)
        return p.wait()


if __name__ == "__main__":
    sys.exit(main())
