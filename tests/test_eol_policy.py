import subprocess

def test_python_worktrees_are_lf():
    out = subprocess.run(["git", "ls-files", "--eol", "--", "*.py"],
                         check=True, capture_output=True, text=True).stdout
    offenders = [ln for ln in out.splitlines()
                 if len(ln.split()) >= 2 and ln.split()[1] in {"w/crlf", "w/mixed"}]
    assert not offenders, "CRLF in tracked *.py worktrees:\n" + "\n".join(offenders)
