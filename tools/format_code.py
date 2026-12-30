"""Formats every R and C++ listing on the site.

R goes through air (https://posit-dev.github.io/air) and C++ through clang-format,
with the settings in air.toml and .clang-format. Run from the project root:

    pip install air-formatter clang-format
    python3 tools/format_code.py
"""
import glob, os, re, subprocess, sys, tempfile, textwrap

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NUMBERS = re.compile(r"c\(\s*(-?[\d.]+(?:\s*,\s*-?[\d.]+){14,})\s*\)")


def run(cmd, text=None):
    return subprocess.run(cmd, input=text, capture_output=True, text=True, cwd=ROOT)


def format_r(code):
    """air puts one argument per line, which is wrong for long vectors of data: protect them."""
    saved = []

    def hide(m):
        saved.append(re.split(r"\s*,\s*", m.group(1).strip()))
        return f"NUMBERS_{len(saved) - 1}_"

    body = NUMBERS.sub(hide, code)
    with tempfile.NamedTemporaryFile("w", suffix=".R", dir=ROOT, delete=False) as f:
        f.write(body)
    try:
        r = run(["air", "format", f.name])
        if r.returncode:
            sys.stderr.write(f"air failed: {r.stderr[:300]}\n{code[:200]}\n")
            return code
        out = open(f.name).read()
    finally:
        os.unlink(f.name)

    def show(m):
        indent = len(m.string[: m.start()].rsplit("\n", 1)[-1]) - len(m.string[: m.start()].rsplit("\n", 1)[-1].lstrip())
        pad = " " * (indent + 2)
        return "c(\n" + textwrap.fill(", ".join(saved[int(m.group(1))]), 84, initial_indent=pad, subsequent_indent=pad) + "\n" + " " * indent + ")"

    return re.sub(r"NUMBERS_(\d+)_", show, out)


def format_cpp(code):
    r = run(["clang-format", "--assume-filename=x.cpp"], code)
    return code if r.returncode else r.stdout


def format_qmd(path):
    lines = open(path).read().split("\n")
    out, i, changed = [], 0, 0
    while i < len(lines):
        m = re.match(r"^```\{(r|Rcpp)\b(.*)\}\s*$", lines[i]) or re.match(r"^```(cpp)()\s*$", lines[i])
        out.append(lines[i])
        i += 1
        if not m:
            continue
        head, body = [], []
        while re.match(r"^(#|//)\| ", lines[i]):
            head.append(lines[i]); i += 1
        while not lines[i].startswith("```"):
            body.append(lines[i]); i += 1
        code = "\n".join(body)
        if code.strip() and not any(k in code for k in ("...", "/* ", 'cppFunction("')):
            new = (format_r if m.group(1) == "r" else format_cpp)(code + "\n").strip("\n")
            changed += new != code
            body = new.split("\n")
        out += head + body
    open(path, "w").write("\n".join(out))
    return changed


if __name__ == "__main__":
    for p in sorted(glob.glob(f"{ROOT}/hmm/code/*.R")) + [f"{ROOT}/rcpp/gibbslm/R/gibbs_lm.R", f"{ROOT}/rcpp/gibbslm/tests/testthat/test-gibbs_lm.R"]:
        s = open(p).read(); open(p, "w").write(format_r(s))
    for p in sorted(glob.glob(f"{ROOT}/hmm/code/*.cpp")) + [f"{ROOT}/rcpp/gibbslm/src/gibbs.cpp"]:
        s = open(p).read(); open(p, "w").write(format_cpp(s))
    for p in sorted(glob.glob(f"{ROOT}/hmm/*.qmd") + glob.glob(f"{ROOT}/rcpp/*.qmd") + glob.glob(f"{ROOT}/bayes/*.qmd")) + [f"{ROOT}/Forecasting.Rmd"]:
        print(f"{os.path.relpath(p, ROOT)}: {format_qmd(p)} blocks changed")
