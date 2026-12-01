"""Run the authors' original Python 2 scripts (github.com/mehdiKeramati/HomeoRL) under Python 3 with
the minimum mechanical changes, and save their logged arrays for comparison with our implementation.

Usage:  python crosscheck/run_original.py /path/to/HomeoRL [job ...]

Changes applied to each script (the model is not touched):
  * Python 2 print statements are replaced by `pass`;
  * integer divisions and float-valued counters that feed range() or array indices are cast to int
    (old numpy accepted float indices);
  * the final plotting calls are removed and a numpy.savez of the logged arrays is appended;
  * the number of simulated animals/runs is set to match our experiments (listed per job).
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

JOBS = {
    "fig8_reinforcement": dict(
        src="Satiation vs. Reinforcement/Reinforcement test.py",
        subs=[(r"^(\s*trialCount\s*)= state\[3\]", r"\1= int(state[3])"),
              (r"^(\s*exState\s*)= state\[0\]", r"\1= int(state[0])")],
        tail="numpy.savez(OUT, green=greenLeverPress, yellow=yellowLeverPress, h=internalStateLog, "
             "Og=estimatedOutcomeOnGreenLog, Oy=estimatedOutcomeOnYellowLog)\n"),
    "fig10_single": dict(
        src="Taste-induced obesity/Tasty or non-tasty.py",
        subs=[(r"^alpha = 0\.7", "alpha = 0.25"), (r"^trialsNum = 300", "trialsNum = 400"), (r"^runsNum = 200", "runsNum = 2000")],
        tail="numpy.savez(OUT, h_normal=aveInState1, h_tasty=aveInState2, food_normal=aveOutcome1, food_tasty=aveOutcome2)\n"),
    "fig10_multi": dict(
        src="Taste-induced obesity/Tasty vs non-tasty.py", subs=[],
        tail="numpy.savez(OUT, action=aveAction, h=aveInState)\n"),
    "fig5_risk": dict(
        src="Risk Aversion/CPP version.py",
        subs=[(r"^trialsNum = 30\b", "trialsNum = 300"), (r"^runsNum = 1\b", "runsNum = 2000")],
        tail="numpy.savez(OUT, exstate=aveExState, h=aveInState)\n"),
    "fig3_anticipatory": dict(
        src="Anticipatory Response/Anticipatory Shivering 2.1.py",
        subs=[(r"^(trialsNumPerDay\s*)= \(60/trialsForOneAction\)\*24", r"\1= (60//trialsForOneAction)*24"),
              (r"^(animalsNum\s*)= 1\b", r"\1= 500"),
              (r"^(daysNumInBlock\s*)= math.floor\(acquisitionDaysNum/8\)", r"\1= acquisitionDaysNum//8")],
        tail="numpy.savez(OUT, actions=actionLog[:, :, 0, :], states=stateLog[:, :, 0, :])\n"),
}
DROP_TOPLEVEL = ("plot", "pylab.show")


def patch(text: str, job: dict, out: Path) -> str:
    lines = []
    for line in text.replace("\r\n", "\n").split("\n"):
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]
        if re.match(r"print\b", stripped) and not stripped.startswith("print("):
            line = indent + "pass"
        if not indent and stripped.startswith(DROP_TOPLEVEL):
            continue
        for pat, rep in job["subs"]:
            line = re.sub(pat, rep, line)
        lines.append(line)
    return "\n".join(lines) + f"\nOUT = {str(out)!r}\n" + job["tail"]


def main():
    src_root = Path(sys.argv[1])
    jobs = sys.argv[2:] or list(JOBS)
    work = HERE / "patched"
    outdir = HERE / "original_outputs"
    work.mkdir(exist_ok=True)
    outdir.mkdir(exist_ok=True)
    for name in jobs:
        job = JOBS[name]
        text = (src_root / job["src"]).read_text(encoding="latin-1")
        script = work / f"{name}.py"
        script.write_text(patch(text, job, outdir / f"{name}.npz"))
        print(f"running {name} ...", flush=True)
        subprocess.run([sys.executable, "-I", str(script)], check=True, cwd=work,
                       env={"MPLBACKEND": "Agg", "PATH": "/usr/bin:/bin", "HOME": str(work)})


if __name__ == "__main__":
    main()
