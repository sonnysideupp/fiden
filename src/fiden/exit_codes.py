"""What fiden's exit codes mean. Verdicts first, then the two codes that are never a verdict:

    code  meaning
    0     ACCEPTED (and every command that succeeded)
    1     REJECTED (`fiden checks ci`: new failures)
    2     INCONCLUSIVE: no verdict either way (runs unscored, too many live calls, over --max-runs)
    3     INSUFFICIENT_EVIDENCE: the test split could not show any change to be better
          (`fiden power`: no change could be accepted here)
    4     `fiden optimize` stopped before searching: no change could pass the gate
          (`fiden verify`: could not read a side)
    64    usage error: a bad flag or value, a mistake in fiden.toml, a missing input or setup step
          (EX_USAGE)
          (`fiden train run`: a refusal: changed rows, no backend library, too little free disk)
          (`fiden plugins --check`: a plugin that does not load)
          (`fiden gate`: the val check refused a candidate config; nothing was run, no look spent)
    70    internal error: fiden or the project's code crashed; the traceback is on stderr (EX_SOFTWARE)
          (a service fiden talks to could not be reached: a network failure, one line)
          (`fiden train run`: training started and failed; a one-line reason, no traceback)
    130   interrupted (Ctrl-C)

The verdict codes 0 to 3 are the ones fiden has always used. Before 64 and 70 existed, a usage
error exited 2 (argparse's code, which read as INCONCLUSIVE) and a crash 1 (which read as REJECTED);
CI that reads the code should also check that gate.json was written (templates/github)."""

ACCEPTED, REJECTED, INCONCLUSIVE, INSUFFICIENT_EVIDENCE = 0, 1, 2, 3
USAGE = 64
INTERNAL = 70
INTERRUPTED = 130

VERDICT_EXIT = {
    "ACCEPTED": ACCEPTED,
    "REJECTED": REJECTED,
    "INCONCLUSIVE": INCONCLUSIVE,
    "INSUFFICIENT_EVIDENCE": INSUFFICIENT_EVIDENCE,
}
